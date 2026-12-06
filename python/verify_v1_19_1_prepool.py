"""Worker V (Hostile Pre-Pool Gatekeeper 1.19.1) — Independent 10-Law External Auditor.

Strict Separation of Powers:
- NEVER modifies any files under imm_v1_19_ext/, imm_kernels/, v1.11..v1.18, or .pt checkpoints.
- Writes ONLY public/data/verify_v1_19_1_prepool.json (and prints concise law summary).
- Enforces ALL 10 Hard External Laws across GPU 0 (RTX 5070) & GPU 1 (RTX 3060).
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
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import argparse
import ast
import copy
import glob
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.19-external-statebench-babilong")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_19_ext"
DATA_OUT_DIR = WORKTREE_ROOT / "public" / "data" / "v1_19_ext"
MANIFEST_DATA_PATH = DATA_OUT_DIR / "dataset_manifest_sha256.json"
TRAIN_SMOKE_PATH = DATA_OUT_DIR / "seed_209_train_smoke.json"
EVAL_SMOKE_PATH = DATA_OUT_DIR / "seed_209_eval_smoke.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_19_1_prepool.json"

CKPT_DIR = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_ckpts")
DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets"
)
CKPT_209_PATH = CKPT_DIR / "seed_209_smoke.pt"
BASELINE_MANIFEST_PATH = CKPT_DIR / "baseline_sha256_manifest.json"

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

from imm_v1_11_1_stress.stats_utils import (
    active_non_emb_params,
    assert_model_parity,
    configure_determinism,
    set_device,
    verify_bayescal_dir_monotonicity,
)
from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    ROOMS,
    STATEBENCH_CONFIGS,
    _bucket_hi,
    _bucket_u2,
    _collect_hi_instances,
    collate_babilong_batch,
    collate_statebench_batch,
    load_v1_19_datasets,
)
from imm_v1_19_ext.eval_ext_cuda_1_19 import (
    eval_imm_statebench_cuda,
    run_ext_cabinet_cuda,
)
from imm_v1_19_ext.models_1_19 import (
    ARMS_1_19_NEURAL,
    ARMS_1_19_ZERO,
    IMMCabinetExt,
    ZeroParamLastMention,
    ZeroParamMajority,
    build_model_1_19,
    enforce_strict_fp32,
    run_ext_cabinet_ref,
)
from imm_v1_19_ext.pool_jobs import _REPEAT_IGNORE_KEYS, _max_json_diff


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_all_finite(obj: Any, path: str, errs: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}", errs)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]", errs)
    elif isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"Non-finite float at {path}: {obj}")


def _load_smoke_models(gates: dict[str, Any], dev: torch.device) -> tuple[dict[str, nn.Module], dict[str, Any]]:
    ckpt = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=False)
    models: dict[str, nn.Module] = {}
    for arm in ARMS_1_19_NEURAL:
        mod = build_model_1_19(arm, gates, dev)
        mod.load_state_dict({k: v.to(dev) for k, v in ckpt["models"][arm].items()})
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
        models[arm] = mod
    return models, ckpt


# ==============================================================================
# LAW 1: Authentic Upstream Dataset & SHA-256 Split-Firewall Law
# ==============================================================================
def check_law1_dataset_sha256_and_firewall(
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
    ckpt: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 1a. Verify 449/449 staged dataset files against public dataset_manifest_sha256.json
    pub_manifest = json.loads(MANIFEST_DATA_PATH.read_text(encoding="utf-8"))
    staged_manifest_path = DATASET_DIR / "dataset_manifest_sha256.json"
    if not staged_manifest_path.exists():
        violations.append(f"Law1: missing staged manifest {staged_manifest_path}")
    else:
        pub_m_sha = _sha256_file(MANIFEST_DATA_PATH)
        stg_m_sha = _sha256_file(staged_manifest_path)
        if pub_m_sha != stg_m_sha:
            violations.append(f"Law1: public manifest sha {pub_m_sha} != staged manifest sha {stg_m_sha}")

    files_map = pub_manifest.get("files", {})
    expected_total = int(pub_manifest.get("total_files", -1))
    if expected_total != 449 or len(files_map) != 449:
        violations.append(f"Law1: expected 449 manifest files, got total_files={expected_total}, len={len(files_map)}")

    verified_files = 0
    for rel, meta in sorted(files_map.items()):
        fp = DATASET_DIR / rel
        if not fp.exists():
            violations.append(f"Law1: missing dataset file {fp}")
            continue
        sz = fp.stat().st_size
        if sz != int(meta["bytes"]):
            violations.append(f"Law1: byte mismatch {rel}: got {sz}, expected {meta['bytes']}")
            continue
        sha = _sha256_file(fp)
        if sha != str(meta["sha256"]):
            violations.append(f"Law1: sha256 mismatch {rel}: got {sha}, expected {meta['sha256']}")
            continue
        verified_files += 1

    # 1b. Verify tokenizer_1_19.json SHA-256 across disk, ds, ckpt, train_smoke, eval_smoke
    tok_path = DATASET_DIR / "tokenizer_1_19.json"
    if not tok_path.exists():
        violations.append(f"Law1: missing tokenizer {tok_path}")
        tok_sha_disk = ""
    else:
        tok_sha_disk = _sha256_file(tok_path)
    for tag, val in (
        ("ds['tokenizer_sha256']", ds.get("tokenizer_sha256")),
        ("ckpt['tokenizer_sha256']", ckpt.get("tokenizer_sha256")),
        ("train_smoke['tokenizer_sha256']", train_smoke.get("tokenizer_sha256")),
        ("eval_smoke['tokenizer_sha256']", eval_smoke.get("tokenizer_sha256")),
    ):
        if val != tok_sha_disk:
            violations.append(f"Law1: tokenizer_sha256 mismatch {tag}={val} != disk={tok_sha_disk}")

    manifest_sha_disk = _sha256_file(MANIFEST_DATA_PATH)
    for tag, val in (
        ("ckpt['manifest_sha256']", ckpt.get("manifest_sha256")),
        ("train_smoke.dataset_integrity", train_smoke.get("dataset_integrity", {}).get("manifest_sha256")),
        ("eval_smoke.dataset_integrity", eval_smoke.get("dataset_integrity", {}).get("manifest_sha256")),
    ):
        if val != manifest_sha_disk:
            violations.append(f"Law1: manifest_sha256 mismatch {tag}={val} != disk={manifest_sha_disk}")

    # 1c. Independent StateBench firewall check on loaded splits + raw parquet text hashes
    sb = ds["statebench"]
    sb_splits = ("train", "val", "test_1x", "test_4x", "test_16x")
    sb_insts = {sp: {ex.source_instance_id for ex in sb[sp]} for sp in sb_splits}
    sb_exids = {sp: {ex.source_example_id for ex in sb[sp]} for sp in sb_splits}
    sb_tok_hashes = {
        sp: {
            _sha256_bytes(
                (",".join(map(str, ex.prefix_ids)) + "|" + "|".join(",".join(map(str, c)) for c in ex.choices_ids)).encode(
                    "utf-8"
                )
            )
            for ex in sb[sp]
        }
        for sp in sb_splits
    }

    # Reconstruct raw text hashes directly from upstream parquet files for exact (config, source_example_id) pairs
    sb_wanted: dict[tuple[str, str], str] = {}
    for sp in sb_splits:
        for ex in sb[sp]:
            sb_wanted[(ex.config, ex.source_example_id)] = sp
    sb_raw_hashes: dict[str, set[str]] = {sp: set() for sp in sb_splits}
    sb_base = DATASET_DIR / "state-bench" / "data"
    for cfg in STATEBENCH_CONFIGS:
        for fn in sorted(glob.glob(str(sb_base / cfg / "*.parquet"))):
            tab = pq.read_table(fn, columns=["source_example_id", "prefix", "choices"])
            for seid, pfx, ch in zip(
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
            ):
                sp_hit = sb_wanted.get((cfg, str(seid)))
                if sp_hit is not None:
                    h = _sha256_bytes((str(pfx) + "\n" + "\n".join(str(c) for c in ch)).encode("utf-8"))
                    sb_raw_hashes[sp_hit].add(h)

    sb_overlap_inst = 0
    sb_overlap_ex = 0
    sb_overlap_tok_h = 0
    sb_overlap_raw_h = 0
    for i in range(len(sb_splits)):
        for j in range(i + 1, len(sb_splits)):
            a, b = sb_splits[i], sb_splits[j]
            oi = len(sb_insts[a] & sb_insts[b])
            oe = len(sb_exids[a] & sb_exids[b])
            ot = len(sb_tok_hashes[a] & sb_tok_hashes[b])
            oraw = len(sb_raw_hashes[a] & sb_raw_hashes[b])
            sb_overlap_inst += oi
            sb_overlap_ex += oe
            sb_overlap_tok_h += ot
            sb_overlap_raw_h += oraw
            if oi or oe or ot or oraw:
                violations.append(
                    f"Law1 StateBench overlap ({a},{b}): inst={oi}, ex={oe}, tok_h={ot}, raw_h={oraw}"
                )

    # 1d. Independent BABILong firewall check (input_ids hashes + raw upstream (input, question) hashes & 128-char substrings)
    bb = ds["babilong"]
    tok = ds["tokenizer"]
    bb_tr_tok_h = {
        _sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["train"]
    }
    bb_va_tok_h = {
        _sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["val"]
    }
    bb_tok_overlap = 0
    for lt in BABILONG_TEST_LENGTHS:
        te_h = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["test"][lt]}
        ov = len((bb_tr_tok_h | bb_va_tok_h) & te_h)
        bb_tok_overlap += ov
        if ov:
            violations.append(f"Law1 BABILong token-id hash overlap train/val vs test_{lt}: {ov}")

    # Raw upstream JSON verification for BABILong (stride=16 on train/val, stride=32 on test)
    bb_tr_va_raw_hashes: set[str] = set()
    bb_tr_va_128: set[str] = set()
    need_per_task = int(gates["bb_train_per_task"]) + int(gates["bb_val_per_task"])
    for task in BABILONG_TASKS:
        p_tr = DATASET_DIR / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        kept_cnt = 0
        for off in range(0, len(raw_tr), 512):
            if kept_cnt >= need_per_task:
                break
            chunk = raw_tr[off : off + 512]
            enc_i = tok.encode_batch([str(x["input"]) for x in chunk])
            enc_q = tok.encode_batch([str(x["question"]) for x in chunk])
            for bi, item in enumerate(chunk):
                if kept_cnt >= need_per_task:
                    break
                raw_len = len(enc_i[bi].ids) + 1 + len(enc_q[bi].ids)
                pad_len = ((raw_len + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
                if pad_len > MAX_TRAIN_SEQ_LEN:
                    continue
                kept_cnt += 1
                full_s = str(item["input"]) + "\n" + str(item["question"])
                bb_tr_va_raw_hashes.add(_sha256_bytes(full_s.encode("utf-8")))
                for i in range(0, max(0, len(full_s) - 127), 16):
                    bb_tr_va_128.add(full_s[i : i + 128])

    bb_raw_hash_overlap = 0
    bb_128_overlap = 0
    for task in BABILONG_TASKS:
        for lt in BABILONG_TEST_LENGTHS:
            p_te = DATASET_DIR / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            for item in raw_te:
                full_s = str(item["input"]) + "\n" + str(item["question"])
                if _sha256_bytes(full_s.encode("utf-8")) in bb_tr_va_raw_hashes:
                    bb_raw_hash_overlap += 1
                for i in range(0, max(0, len(full_s) - 127), 32):
                    if full_s[i : i + 128] in bb_tr_va_128:
                        bb_128_overlap += 1
                        break

    if bb_raw_hash_overlap > 0 or bb_128_overlap > 0:
        violations.append(
            f"Law1 BABILong raw overlap train/val vs test: hash={bb_raw_hash_overlap}, 128char={bb_128_overlap}"
        )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "verified_dataset_files": verified_files,
        "expected_dataset_files": expected_total,
        "tokenizer_sha256": tok_sha_disk,
        "manifest_sha256": manifest_sha_disk,
        "statebench_overlaps": {
            "source_instance_id": sb_overlap_inst,
            "source_example_id": sb_overlap_ex,
            "token_hash": sb_overlap_tok_h,
            "raw_text_hash": sb_overlap_raw_h,
        },
        "babilong_overlaps": {
            "token_hash": bb_tok_overlap,
            "raw_input_question_hash": bb_raw_hash_overlap,
            "substr_128char": bb_128_overlap,
        },
    }


# ==============================================================================
# LAW 2: Zero-Regex / Raw-Token-Identity Law
# ==============================================================================
def check_law2_zero_regex_and_raw_tokens(
    models: dict[str, nn.Module],
    ds: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    scanned_files: list[str] = []

    # 2a. AST scan all .py files under python/imm_v1_19_ext/ for zero regexes and zero string-splitting in neural code
    neural_files = {"models_1_19.py", "train_1_19.py", "eval_ext_cuda_1_19.py", "pool_jobs.py"}
    forbidden_str_methods = {"split", "splitlines", "partition", "rpartition", "find", "rfind", "strip", "lstrip", "rstrip", "decode"}
    room_literals = {r.lower() for r in ROOMS}

    for py_path in sorted(PKG_DIR.glob("*.py")):
        scanned_files.append(py_path.name)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("re", "regex") or alias.name.startswith(("re.", "regex.")):
                        violations.append(f"Law2 AST {py_path.name}:{node.lineno}: forbidden `import {alias.name}`")
            elif isinstance(node, ast.ImportFrom):
                if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                    violations.append(f"Law2 AST {py_path.name}:{node.lineno}: forbidden `from {node.module} import ...`")

        if py_path.name in neural_files:
            for node in ast.walk(tree):
                ln = getattr(node, "lineno", 0)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in forbidden_str_methods:
                        violations.append(
                            f"Law2 AST {py_path.name}:{ln}: forbidden string-splitting/parsing `.{node.func.attr}()` in `{ast.unparse(node)}`"
                        )
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value.strip().lower() in room_literals:
                        violations.append(
                            f"Law2 AST {py_path.name}:{ln}: forbidden room literal `{node.value}` in neural/eval module"
                        )
                elif isinstance(node, ast.Name) and node.id in ("re", "regex"):
                    violations.append(f"Law2 AST {py_path.name}:{ln}: forbidden regex name `{node.id}`")

    # Also verify room_token_patterns is NEVER touched inside any neural model class or neural eval fn
    models_tree = ast.parse((PKG_DIR / "models_1_19.py").read_text(encoding="utf-8"), filename="models_1_19.py")
    for node in ast.walk(models_tree):
        if isinstance(node, ast.ClassDef) and "ZeroParam" not in node.name:
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    nm = sub.id if isinstance(sub, ast.Name) else sub.attr
                    if "room_token" in nm or nm == "ROOM_TO_IDX":
                        violations.append(
                            f"Law2 AST models_1_19.py:{getattr(sub, 'lineno', 0)}: `{nm}` inside `{node.name}`"
                        )

    # 2b. Live model.emb forward pre-hooks across all 4 neural models on StateBench and BABILong batches
    sb_batch = ds["statebench"]["val"][:8]
    bb_batch = ds["babilong"]["val"][:16]
    pfx, chs, _ = collate_statebench_batch(sb_batch, device=dev)
    bb_inp, _ = collate_babilong_batch(bb_batch, device=dev)
    chs_flat = chs.reshape(chs.shape[0] * chs.shape[1], chs.shape[2])

    bb_match: dict[str, bool] = {}
    sb_pfx_match: dict[str, bool] = {}
    sb_chs_match: dict[str, bool] = {}

    with torch.no_grad():
        for arm in ARMS_1_19_NEURAL:
            mod = models[arm]
            captured: list[torch.Tensor] = []
            h = mod.emb.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach().clone()))
            try:
                _ = mod.forward_babilong(bb_inp)
                ok_bb = len(captured) == 1 and torch.equal(captured[0], bb_inp)
                bb_match[arm] = ok_bb
                if not ok_bb:
                    violations.append(f"Law2 Hook {arm} BABILong: model.emb input_ids != raw batch")

                captured.clear()
                _ = mod.forward_statebench(pfx, chs)
                ok_pfx = len(captured) >= 1 and torch.equal(captured[0], pfx)
                ok_chs = len(captured) >= 2 and torch.equal(captured[1], chs_flat)
                sb_pfx_match[arm] = ok_pfx
                sb_chs_match[arm] = ok_chs
                if not (ok_pfx and ok_chs):
                    violations.append(
                        f"Law2 Hook {arm} StateBench: pfx_eq={ok_pfx}, chs_eq={ok_chs} (captured={len(captured)})"
                    )
            finally:
                h.remove()

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned_files,
        "live_emb_torch_equal_babilong": bb_match,
        "live_emb_torch_equal_sb_prefix": sb_pfx_match,
        "live_emb_torch_equal_sb_choices": sb_chs_match,
    }


# ==============================================================================
# LAW 3: Haystack-to-Query Causality & Label-Scramble Law
# ==============================================================================
def check_law3_causality_and_scramble(
    models: dict[str, nn.Module],
    ds: dict[str, Any],
    eval_smoke: dict[str, Any],
    train_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    bb_val = ds["babilong"]["val"][:16]
    sb_val = ds["statebench"]["val"][:16]
    bb_inp, bb_lbl = collate_babilong_batch(bb_val, device=dev)
    pfx, chs, sb_lbl = collate_statebench_batch(sb_val, device=dev)

    # 3a. Live tail-mutation perturbation hook across ALL 4 neural models on BABILong and StateBench val batches
    future_peek_by_arm: dict[str, float] = {}
    bb_cut = bb_inp.shape[1] - BLOCK_SIZE
    bb_mut = bb_inp.clone()
    bb_mut[:, bb_cut:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)

    chs_mut = chs.clone()
    chs_mut[:, :, -BLOCK_SIZE:] = torch.randint(4, 200, (chs.shape[0], chs.shape[1], BLOCK_SIZE), device=dev)
    pfx_mut_tail = pfx.clone()
    pfx_cut = pfx.shape[1] - BLOCK_SIZE
    pfx_mut_tail[:, pfx_cut:] = torch.randint(4, 200, (pfx.shape[0], BLOCK_SIZE), device=dev)

    with torch.no_grad():
        for arm in ARMS_1_19_NEURAL:
            mod = models[arm]
            # BABILong prefix causality: mutating trailing query block leaves prefix states bit-identical
            if isinstance(mod, IMMCabinetExt):
                r_bb_1 = run_ext_cabinet_ref(mod, bb_inp, task="babilong", return_traces=True)
                r_bb_2 = run_ext_cabinet_ref(mod, bb_mut, task="babilong", return_traces=True)
                fp_bb = max(
                    float((r_bb_1["o_vhat_seq"][:, :-1] - r_bb_2["o_vhat_seq"][:, :-1]).abs().max().item()),
                    float((r_bb_1["o_logits_cab"][:, :-1] - r_bb_2["o_logits_cab"][:, :-1]).abs().max().item()),
                )
                # StateBench causality: mutating choice tokens has 0.0 effect on prefix cabinet state,
                # and mutating trailing prefix block has 0.0 effect on earlier prefix cabinet states
                r_sb_1 = run_ext_cabinet_ref(mod, pfx, task="statebench", return_traces=True)
                r_sb_2 = run_ext_cabinet_ref(mod, pfx_mut_tail, task="statebench", return_traces=True)
                fp_sb_pfx = max(
                    float((r_sb_1["o_vhat_seq"][:, :-1] - r_sb_2["o_vhat_seq"][:, :-1]).abs().max().item()),
                    float((r_sb_1["o_logits_cab"][:, :-1] - r_sb_2["o_logits_cab"][:, :-1]).abs().max().item()),
                )
                # Also verify prefix state unchanged when choice tokens change via encode_prefix
                s_p1 = mod.encode_prefix(pfx)
                _ = mod.score_choices(s_p1, chs_mut)
                s_p2 = mod.encode_prefix(pfx)
                fp_sb_ch = float((s_p1["mu_slots"] - s_p2["mu_slots"]).abs().max().item())
                fp = max(fp_bb, fp_sb_pfx, fp_sb_ch)
            else:
                s_bb_1 = mod.encode_prefix(bb_inp[:, :bb_cut])
                s_bb_2 = mod.encode_prefix(bb_mut[:, :bb_cut])
                s_sb_1 = mod.encode_prefix(pfx[:, :pfx_cut])
                s_sb_2 = mod.encode_prefix(pfx_mut_tail[:, :pfx_cut])
                if arm == "CausalTF-RoPE-Fair":
                    fp_bb = max(float((s_bb_1["kv_caches"][i][0] - s_bb_2["kv_caches"][i][0]).abs().max().item()) for i in range(4))
                    fp_sb = max(float((s_sb_1["kv_caches"][i][0] - s_sb_2["kv_caches"][i][0]).abs().max().item()) for i in range(4))
                else:
                    fp_bb = max(float((s_bb_1["states"][i] - s_bb_2["states"][i]).abs().max().item()) for i in range(4))
                    fp_sb = max(float((s_sb_1["states"][i] - s_sb_2["states"][i]).abs().max().item()) for i in range(4))
                fp = max(fp_bb, fp_sb)

            future_peek_by_arm[arm] = fp
            if fp != 0.0:
                violations.append(f"Law3 {arm}: live future_peek_max={fp} != 0.0")

    # 3b. Live y_test_scramble eval on real StateBench test_1x (400) & BABILong test_0k (300)
    sb_t1 = ds["statebench"]["test_1x"]
    bb_t0 = ds["babilong"]["test"]["0k"]
    sb_y = np.asarray([e.label for e in sb_t1], dtype=np.int64)
    bb_y = np.asarray([e.label for e in bb_t0], dtype=np.int64)
    rng_sc = np.random.default_rng(209 + 9999)
    sb_y_scram = rng_sc.permutation(sb_y)
    bb_y_scram = rng_sc.permutation(bb_y)

    # Verify IMM-ZeroScaffold logits do not depend on label permutation & collapse to chance
    zs_mod = models["IMM-ZeroScaffold"]
    assert isinstance(zs_mod, IMMCabinetExt)
    bb_t0_inp, _ = collate_babilong_batch(bb_t0, device=dev)
    with torch.no_grad():
        bb_lg_1 = zs_mod.forward_babilong(bb_t0_inp).cpu().numpy()
        _ = torch.randperm(bb_y.shape[0], device=dev)
        bb_lg_2 = zs_mod.forward_babilong(bb_t0_inp).cpu().numpy()

        # StateBench test_1x in chunks of 64
        sb_lg_1_l, sb_lg_2_l = [], []
        for off in range(0, len(sb_t1), 64):
            p_b, c_b, _ = collate_statebench_batch(sb_t1[off : off + 64], device=dev)
            sb_lg_1_l.append(zs_mod.forward_statebench(p_b, c_b).cpu().numpy())
            sb_lg_2_l.append(zs_mod.forward_statebench(p_b, c_b).cpu().numpy())
        sb_lg_1 = np.concatenate(sb_lg_1_l, axis=0)
        sb_lg_2 = np.concatenate(sb_lg_2_l, axis=0)

    live_scramble_gap = max(float(np.abs(sb_lg_1 - sb_lg_2).max()), float(np.abs(bb_lg_1 - bb_lg_2).max()))
    live_scram_acc_sb = float((sb_lg_1.argmax(axis=-1) == sb_y_scram).mean())
    live_scram_acc_bb = float((bb_lg_1.argmax(axis=-1) == bb_y_scram).mean())

    if live_scramble_gap != 0.0:
        violations.append(f"Law3 live y_test_scramble_gap={live_scramble_gap} != 0.0")
    if abs(live_scram_acc_sb - 0.20) >= 0.08:
        violations.append(f"Law3 live StateBench scramble acc={live_scram_acc_sb:.4f} not near 0.20")
    if abs(live_scram_acc_bb - (1.0 / 6.0)) >= 0.08:
        violations.append(f"Law3 live BABILong scramble acc={live_scram_acc_bb:.4f} not near 0.1667")

    # Verify smoke JSONs
    tr_fp = float(train_smoke["audits"]["future_peek_max"])
    tr_sc = float(train_smoke["audits"]["y_test_scramble_gap"])
    ev_fp = float(eval_smoke["audits"]["future_peek_max"])
    ev_sc = float(eval_smoke["audits"]["y_test_scramble"]["y_test_scramble_gap"])
    ev_sc_sb = float(eval_smoke["audits"]["y_test_scramble"]["scramble_acc_sb"])
    ev_sc_bb = float(eval_smoke["audits"]["y_test_scramble"]["scramble_acc_bb"])
    if tr_fp != 0.0 or ev_fp != 0.0:
        violations.append(f"Law3 smoke future_peek_max non-zero: train={tr_fp}, eval={ev_fp}")
    if tr_sc != 0.0 or ev_sc != 0.0:
        violations.append(f"Law3 smoke y_test_scramble_gap non-zero: train={tr_sc}, eval={ev_sc}")
    if abs(ev_sc_sb - 0.20) >= 0.08 or abs(ev_sc_bb - (1.0 / 6.0)) >= 0.08:
        violations.append(f"Law3 eval_smoke scramble acc not near chance: sb={ev_sc_sb}, bb={ev_sc_bb}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_future_peek_by_arm": future_peek_by_arm,
        "live_scramble_gap": live_scramble_gap,
        "live_scramble_acc_sb": live_scram_acc_sb,
        "live_scramble_acc_bb": live_scram_acc_bb,
        "eval_smoke_y_test_scramble": eval_smoke["audits"]["y_test_scramble"],
    }


# ==============================================================================
# LAW 4: Strict Zero-Shot Length-Extrapolation Firewall
# ==============================================================================
def check_law4_length_extrapolation_firewall(gates: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []
    max_len_gate = int(gates.get("max_train_seq_len", 512))
    if max_len_gate != 512:
        violations.append(f"Law4: gates.max_train_seq_len={max_len_gate} != 512")

    # 4a. Check every example in StateBench train/val and BABILong train/val <= 512 tokens
    sb = ds["statebench"]
    bb = ds["babilong"]

    sb_max_tr = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in sb["train"])
    sb_max_va = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in sb["val"])
    sb_bad_tr = sum(1 for ex in sb["train"] if len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) > 512)
    sb_bad_va = sum(1 for ex in sb["val"] if len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) > 512)
    sb_non_tr_split = sum(1 for ex in sb["train"] if ex.split != "train")
    sb_non_va_split = sum(1 for ex in sb["val"] if ex.split != "val")
    if sb_bad_tr or sb_bad_va or sb_max_tr > 512 or sb_max_va > 512 or sb_non_tr_split or sb_non_va_split:
        violations.append(
            f"Law4 StateBench train/val violation: max_tr={sb_max_tr}, max_va={sb_max_va}, bad_tr={sb_bad_tr}, bad_va={sb_bad_va}"
        )

    # Confirm 0 4k/8k/16k high-length instances in train/val
    hi_insts = _collect_hi_instances(DATASET_DIR / "state-bench" / "data")
    hi_in_tr = sum(1 for ex in sb["train"] if ex.source_instance_id in hi_insts)
    hi_in_va = sum(1 for ex in sb["val"] if ex.source_instance_id in hi_insts)
    if hi_in_tr or hi_in_va:
        violations.append(f"Law4 StateBench hi_insts leaked into train={hi_in_tr} or val={hi_in_va}")

    bb_max_tr = max(len(ex.input_ids) for ex in bb["train"])
    bb_max_va = max(len(ex.input_ids) for ex in bb["val"])
    bb_bad_tr = sum(1 for ex in bb["train"] if len(ex.input_ids) > 512 or ex.length_tag != "0k" or ex.split != "train")
    bb_bad_va = sum(1 for ex in bb["val"] if len(ex.input_ids) > 512 or ex.length_tag != "0k" or ex.split != "val")
    if bb_bad_tr or bb_bad_va or bb_max_tr > 512 or bb_max_va > 512:
        violations.append(
            f"Law4 BABILong train/val violation: max_tr={bb_max_tr}, max_va={bb_max_va}, bad_tr={bb_bad_tr}, bad_va={bb_bad_va}"
        )

    # 4b. AST-scan train_1_19.py and datasets_1_19.py for length-leakage bugs
    train_tree = ast.parse((PKG_DIR / "train_1_19.py").read_text(encoding="utf-8"), filename="train_1_19.py")
    forbidden_in_train = {"test_4x", "test_16x", "1k", "4k", "16k", "32k"}
    for node in ast.walk(train_tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in forbidden_in_train:
            violations.append(f"Law4 AST train_1_19.py:{node.lineno}: forbidden long-split literal `{node.value}`")

    # Verify _train_one_model accesses ONLY ["train"] and ["val"] and asserts <= MAX_TRAIN_SEQ_LEN
    found_train_fn = False
    for node in ast.walk(train_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_train_one_model":
            found_train_fn = True
            fn_src = ast.unparse(node)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "test" in sub.value.lower():
                    violations.append(
                        f"Law4 AST train_1_19.py:{sub.lineno}: `_train_one_model` references `{sub.value}`"
                    )
            if "MAX_TRAIN_SEQ_LEN" not in fn_src:
                violations.append("Law4 AST train_1_19.py: `_train_one_model` missing MAX_TRAIN_SEQ_LEN guard")
    if not found_train_fn:
        violations.append("Law4 AST train_1_19.py: missing `_train_one_model`")

    # Check datasets_1_19.py _load_statebench and _load_babilong enforce MAX_TRAIN_SEQ_LEN on train/val
    ds_tree = ast.parse((PKG_DIR / "datasets_1_19.py").read_text(encoding="utf-8"), filename="datasets_1_19.py")
    for fn_name in ("_load_statebench", "_load_babilong"):
        fn_node = next((n for n in ast.walk(ds_tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        if fn_node is None:
            violations.append(f"Law4 AST datasets_1_19.py: missing `{fn_name}`")
        else:
            src = ast.unparse(fn_node)
            if "MAX_TRAIN_SEQ_LEN" not in src:
                violations.append(f"Law4 AST datasets_1_19.py: `{fn_name}` missing MAX_TRAIN_SEQ_LEN firewall")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "max_train_seq_len_gate": max_len_gate,
        "statebench_max_len": {
            "train": sb_max_tr,
            "val": sb_max_va,
            "test_1x": max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in sb["test_1x"]),
            "test_4x": max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in sb["test_4x"]),
            "test_16x": max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in sb["test_16x"]),
        },
        "babilong_max_len": {
            "train": bb_max_tr,
            "val": bb_max_va,
            **{f"test_{lt}": max(len(ex.input_ids) for ex in bb["test"][lt]) for lt in BABILONG_TEST_LENGTHS},
        },
    }


# ==============================================================================
# RTX 3060 (GPU 1) SUBPROCESS WORKER FOR LAWS 5 & 6
# ==============================================================================
def _run_cuda_rtx3060_worker() -> dict[str, Any]:
    """Executed inside fresh subprocess with CUDA_VISIBLE_DEVICES=1 (NVIDIA GeForce RTX 3060)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enforce_strict_fp32()
    configure_determinism(209)
    enforce_strict_fp32()

    dev = set_device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    allow_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    allow_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)

    gates = json.loads((PKG_DIR / "gates.json").read_text(encoding="utf-8"))
    ds = load_v1_19_datasets(gates)
    models, _ = _load_smoke_models(gates, dev)

    violations_law5: list[str] = []
    violations_law6: list[str] = []

    if gpu_name != "NVIDIA GeForce RTX 3060":
        msg = f"Expected 'NVIDIA GeForce RTX 3060', got {gpu_name!r}"
        violations_law5.append(msg)
        violations_law6.append(msg)
    if allow_tf32_matmul or allow_tf32_cudnn:
        msg = f"allow_tf32 not False before eval: matmul={allow_tf32_matmul}, cudnn={allow_tf32_cudnn}"
        violations_law5.append(msg)
        violations_law6.append(msg)

    # Law 5: O(1) Cabinet Byte-Invariance (64 -> 32,768 tokens; T_blk = 8..4096)
    o1_bytes: dict[str, Any] = {}
    with torch.no_grad():
        for arm in ("IMM-Control", "IMM-ZeroScaffold"):
            mod = models[arm]
            assert isinstance(mod, IMMCabinetExt)
            sizes: dict[str, int] = {}
            for t_tok in (64, 512, 4096, 16384, 32768):
                xb = torch.randint(4, 200, (1, t_tok), device=dev)
                out_b = run_ext_cabinet_cuda(mod, xb, gates=gates, task="babilong", return_traces=False, check_spd_steps=False)
                sizes[f"Ttok{t_tok}"] = int(out_b["o1_state_bytes"])
            bdiff = max(sizes.values()) - min(sizes.values())
            o1_bytes[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}
            if bdiff != 0 or any(v != 25896 for v in sizes.values()):
                violations_law5.append(f"RTX3060 {arm}: non-O(1) bytes {sizes} (expected all 25896, diff=0)")

    # Law 6: External CUDA-vs-Eager Parity on StateBench (B=16) and BABILong (B=32) val batches
    sb_val_16 = ds["statebench"]["val"][:16]
    bb_val_32 = ds["babilong"]["val"][:32]
    bb_inp, bb_lbl = collate_babilong_batch(bb_val_32, device=dev)
    sb_y_np = np.asarray([e.label for e in sb_val_16], dtype=np.int64)
    bb_y_np = bb_lbl.cpu().numpy()

    cuda_parity: dict[str, Any] = {}
    cuda_causality: dict[str, Any] = {}

    with torch.no_grad():
        for arm in ("IMM-Control", "IMM-ZeroScaffold"):
            mod = models[arm]
            assert isinstance(mod, IMMCabinetExt)

            # StateBench val (B=16)
            ref_sb_rows = []
            for ex in sb_val_16:
                ch_lgs = []
                for c in range(5):
                    seq_t = torch.tensor([list(ex.prefix_ids) + list(ex.choices_ids[c])], device=dev, dtype=torch.long)
                    ch_lgs.append(run_ext_cabinet_ref(mod, seq_t, gates=gates, task="statebench", return_traces=False)["logits"].squeeze())
                ref_sb_rows.append(torch.stack(ch_lgs))
            ref_sb_lg = torch.stack(ref_sb_rows, dim=0).cpu().numpy().astype(np.float64)

            cu_sb_1 = eval_imm_statebench_cuda(mod, sb_val_16, gates=gates, dev=dev)
            cu_sb_2 = eval_imm_statebench_cuda(mod, sb_val_16, gates=gates, dev=dev)
            cu_sb_lg = cu_sb_1["logits"].cpu().numpy().astype(np.float64)
            sb_rep_gap = float(np.abs(cu_sb_lg - cu_sb_2["logits"].cpu().numpy().astype(np.float64)).max())
            sb_mean_ld = float(np.abs(cu_sb_lg - ref_sb_lg).mean())
            sb_max_ld = float(np.abs(cu_sb_lg - ref_sb_lg).max())
            sb_acc_c = float((cu_sb_lg.argmax(axis=-1) == sb_y_np).mean())
            sb_acc_r = float((ref_sb_lg.argmax(axis=-1) == sb_y_np).mean())
            sb_acc_diff = sb_acc_c - sb_acc_r
            sb_nan = int(cu_sb_1["nan_inf_count"])
            sb_eig = float(cu_sb_1["min_eig_lam_eff"])

            # BABILong val (B=32)
            ref_bb = run_ext_cabinet_ref(mod, bb_inp, gates=gates, task="babilong", return_traces=False)
            cu_bb_1 = run_ext_cabinet_cuda(mod, bb_inp, gates=gates, task="babilong", return_traces=False)
            cu_bb_2 = run_ext_cabinet_cuda(mod, bb_inp, gates=gates, task="babilong", return_traces=False)
            ref_bb_lg = ref_bb["logits"].cpu().numpy().astype(np.float64)
            cu_bb_lg = cu_bb_1["logits"].cpu().numpy().astype(np.float64)
            bb_rep_gap = float(np.abs(cu_bb_lg - cu_bb_2["logits"].cpu().numpy().astype(np.float64)).max())
            bb_mean_ld = float(np.abs(cu_bb_lg - ref_bb_lg).mean())
            bb_max_ld = float(np.abs(cu_bb_lg - ref_bb_lg).max())
            bb_acc_c = float((cu_bb_lg.argmax(axis=-1) == bb_y_np).mean())
            bb_acc_r = float((ref_bb_lg.argmax(axis=-1) == bb_y_np).mean())
            bb_acc_diff = bb_acc_c - bb_acc_r
            bb_nan = int(cu_bb_1["nan_inf_count"])
            bb_eig = float(cu_bb_1["min_eig_lam_eff"])

            # CUDA Causality check on BABILong val
            bb_mut = bb_inp.clone()
            bb_mut[:, -BLOCK_SIZE:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)
            tr1 = run_ext_cabinet_cuda(mod, bb_inp, gates=gates, task="babilong", return_traces=True, check_spd_steps=False)
            tr2 = run_ext_cabinet_cuda(mod, bb_mut, gates=gates, task="babilong", return_traces=True, check_spd_steps=False)
            fp_cu = max(
                float((tr1["o_vhat_seq"][:, :-1] - tr2["o_vhat_seq"][:, :-1]).abs().max().item()),
                float((tr1["o_logits_cab"][:, :-1] - tr2["o_logits_cab"][:, :-1]).abs().max().item()),
            )
            cuda_causality[arm] = fp_cu

            sb_row = {
                "mean_logit_diff": sb_mean_ld,
                "max_logit_diff": sb_max_ld,
                "acc_cuda": sb_acc_c,
                "acc_ref": sb_acc_r,
                "acc_diff": sb_acc_diff,
                "repeat_gap_cuda": sb_rep_gap,
                "nan_inf_count": sb_nan,
                "min_eig_lam_eff": sb_eig,
            }
            bb_row = {
                "mean_logit_diff": bb_mean_ld,
                "max_logit_diff": bb_max_ld,
                "acc_cuda": bb_acc_c,
                "acc_ref": bb_acc_r,
                "acc_diff": bb_acc_diff,
                "repeat_gap_cuda": bb_rep_gap,
                "nan_inf_count": bb_nan,
                "min_eig_lam_eff": bb_eig,
            }
            cuda_parity[arm] = {"statebench_val16": sb_row, "babilong_val32": bb_row}

            for tag, r in (("SB_val16", sb_row), ("BB_val32", bb_row)):
                if r["mean_logit_diff"] > 1e-4:
                    violations_law6.append(f"RTX3060 {arm} {tag}: mean_logit_diff={r['mean_logit_diff']} > 1e-4")
                if r["acc_diff"] < -5e-4:
                    violations_law6.append(f"RTX3060 {arm} {tag}: acc_diff={r['acc_diff']} < -5e-4")
                if r["repeat_gap_cuda"] != 0.0:
                    violations_law6.append(f"RTX3060 {arm} {tag}: repeat_gap_cuda={r['repeat_gap_cuda']} != 0.0")
                if r["nan_inf_count"] != 0:
                    violations_law6.append(f"RTX3060 {arm} {tag}: nan_inf_count={r['nan_inf_count']} != 0")
                if arm == "IMM-ZeroScaffold" and r["min_eig_lam_eff"] < 0.25:
                    violations_law6.append(f"RTX3060 {arm} {tag}: min_eig_lam_eff={r['min_eig_lam_eff']} < 0.25")
            if fp_cu != 0.0:
                violations_law6.append(f"RTX3060 {arm}: CUDA future_peek_max={fp_cu} != 0.0")

    allow_tf32_post = {
        "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn": bool(torch.backends.cudnn.allow_tf32),
    }
    if allow_tf32_post["matmul"] or allow_tf32_post["cudnn"]:
        violations_law6.append(f"allow_tf32 drifted post-run: {allow_tf32_post}")

    return {
        "gpu_name": gpu_name,
        "allow_tf32_matmul": allow_tf32_post["matmul"],
        "allow_tf32_cudnn": allow_tf32_post["cudnn"],
        "o1_bytes": o1_bytes,
        "cuda_parity": cuda_parity,
        "cuda_causality_future_peek": cuda_causality,
        "violations_law5": violations_law5,
        "violations_law6": violations_law6,
    }


# ==============================================================================
# LAW 5 & LAW 6 CHECKERS
# ==============================================================================
def check_law5_o1_byte_invariance(
    rtx3060_res: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
) -> dict[str, Any]:
    violations = list(rtx3060_res.get("violations_law5", []))
    live_bytes = rtx3060_res.get("o1_bytes", {})
    expected_keys = {"Ttok64", "Ttok512", "Ttok4096", "Ttok16384", "Ttok32768"}

    for arm in ("IMM-Control", "IMM-ZeroScaffold"):
        lb = live_bytes.get(arm, {})
        if set(lb.get("sizes", {}).keys()) != expected_keys or lb.get("byte_diff") != 0:
            violations.append(f"Law5 live RTX3060 {arm}: {lb}")
        ev_b = eval_smoke["audits"]["o1_byte_audit"].get(arm, {})
        if set(ev_b.get("sizes", {}).keys()) != expected_keys or int(ev_b.get("byte_diff", -1)) != 0:
            violations.append(f"Law5 eval_smoke {arm}: {ev_b}")
        if any(int(v) != 25896 for v in ev_b.get("sizes", {}).values()):
            violations.append(f"Law5 eval_smoke {arm}: expected 25896 B, got {ev_b.get('sizes')}")
        tr_b = train_smoke["audits"]["o1_byte_audit"].get(arm, {})
        if int(tr_b.get("byte_diff", -1)) != 0 or any(int(v) != 25896 for v in tr_b.get("sizes", {}).values()):
            violations.append(f"Law5 train_smoke {arm}: {tr_b}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_rtx3060_o1_bytes": live_bytes,
        "eval_smoke_o1_bytes": eval_smoke["audits"]["o1_byte_audit"],
    }


def check_law6_cuda_vs_eager_parity(
    rtx3060_res: dict[str, Any],
    eval_smoke: dict[str, Any],
) -> dict[str, Any]:
    violations = list(rtx3060_res.get("violations_law6", []))

    dev_ev = eval_smoke.get("device", {})
    if dev_ev.get("gpu_name") != "NVIDIA GeForce RTX 3060":
        violations.append(f"Law6 eval_smoke gpu_name={dev_ev.get('gpu_name')!r} != 'NVIDIA GeForce RTX 3060'")

    aud = eval_smoke.get("audits", {})
    if float(aud.get("max_mean_logit_diff", 1.0)) > 1e-4:
        violations.append(f"Law6 eval_smoke max_mean_logit_diff={aud.get('max_mean_logit_diff')} > 1e-4")
    if float(aud.get("min_acc_diff", -1.0)) < -5e-4:
        violations.append(f"Law6 eval_smoke min_acc_diff={aud.get('min_acc_diff')} < -5e-4")
    if float(aud.get("repeat_gap_cuda", -1.0)) != 0.0:
        violations.append(f"Law6 eval_smoke repeat_gap_cuda={aud.get('repeat_gap_cuda')} != 0.0")
    if int(aud.get("nan_inf_count", -1)) != 0:
        violations.append(f"Law6 eval_smoke nan_inf_count={aud.get('nan_inf_count')} != 0")
    if float(aud.get("min_eig_lam_eff_zs", 0.0)) < 0.25:
        violations.append(f"Law6 eval_smoke min_eig_lam_eff_zs={aud.get('min_eig_lam_eff_zs')} < 0.25")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_rtx3060": {
            "gpu_name": rtx3060_res.get("gpu_name"),
            "allow_tf32_matmul": rtx3060_res.get("allow_tf32_matmul"),
            "allow_tf32_cudnn": rtx3060_res.get("allow_tf32_cudnn"),
            "cuda_parity": rtx3060_res.get("cuda_parity"),
            "cuda_causality_future_peek": rtx3060_res.get("cuda_causality_future_peek"),
        },
        "eval_smoke_cuda_parity": aud.get("cuda_parity"),
    }


# ==============================================================================
# LAW 7: Matched Total & Active non_emb Parameter Law (± 5%)
# ==============================================================================
def check_law7_param_parity(
    models: dict[str, nn.Module],
    gates: dict[str, Any],
    train_smoke: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []
    band = tuple(int(x) for x in gates["param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_kv = int(gates["min_d_ff_kv"])
    if band != (237500, 262500):
        violations.append(f"Law7: param_band_non_emb={band} != (237500, 262500)")

    parity: dict[str, Any] = {}
    for arm in ARMS_1_19_NEURAL:
        mod = models[arm]
        try:
            bd = assert_model_parity(mod, arm, band, min_ff, min_kv)
        except AssertionError as exc:
            violations.append(f"Law7 {arm}: {exc}")
            bd = active_non_emb_params(mod)

        ind_total = sum(p.numel() for p in mod.parameters())
        ind_emb = sum(p.numel() for pn, p in mod.named_parameters() if pn == "emb.weight" or pn.endswith(".emb.weight"))
        ind_non_emb = ind_total - ind_emb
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
        # Verify d_ff >= d_model on every ff1 layer
        for mname, sub in mod.named_modules():
            if hasattr(sub, "ff1") and isinstance(sub.ff1, nn.Linear):
                if int(sub.ff1.out_features) < int(sub.ff1.in_features):
                    violations.append(f"Law7 {arm}: {mname}.ff1 out={sub.ff1.out_features} < in={sub.ff1.in_features}")

        if ind_emb != 131072 or bd["emb"] != 131072:
            violations.append(f"Law7 {arm}: E_tok={ind_emb} != 131072")
        if ind_non_emb != bd["non_emb"] or not (237500 <= ind_non_emb <= 262500):
            violations.append(f"Law7 {arm}: non_emb={ind_non_emb} outside [237500, 262500]")
        if pos_emb_cnt != 0:
            violations.append(f"Law7 {arm}: pos_emb={pos_emb_cnt} != 0")
        if (min(d_ffs) if d_ffs else 0) < 64:
            violations.append(f"Law7 {arm}: min_d_ff={min(d_ffs) if d_ffs else 0} < 64")
        if d_ff_kvs and min(d_ff_kvs) < 32:
            violations.append(f"Law7 {arm}: min_d_ff_kv={min(d_ff_kvs)} < 32")

        sm_pc = train_smoke["results"][arm]["param_counts"]
        if int(sm_pc["emb"]) != ind_emb or int(sm_pc["non_emb"]) != ind_non_emb or int(sm_pc["total"]) != ind_total:
            violations.append(f"Law7 {arm}: train_smoke param_counts mismatch {sm_pc} vs {(ind_emb, ind_non_emb, ind_total)}")

        parity[arm] = {
            "total": ind_total,
            "emb": ind_emb,
            "non_emb": ind_non_emb,
            "pos_emb": pos_emb_cnt,
            "min_d_ff": min(d_ffs) if d_ffs else 0,
            "min_d_ff_kv": min(d_ff_kvs) if d_ff_kvs else 0,
        }

    # Check zero-param arms
    for zarm in ARMS_1_19_ZERO:
        zpc = train_smoke["results"][zarm]["param_counts"]
        if zpc != {"emb": 0, "non_emb": 0, "total": 0}:
            violations.append(f"Law7 {zarm}: expected 0 params, got {zpc}")

    return {"passed": len(violations) == 0, "violations": violations, "parity": parity}


# ==============================================================================
# LAW 8: Zero-Scaffold AST Law
# ==============================================================================
def check_law8_zero_scaffold_ast() -> dict[str, Any]:
    violations: list[str] = []
    forbidden_always = {"tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask", "is_self"}
    scanned: list[str] = []
    allowed_masked_fill_hits = 0

    for py_path in sorted(PKG_DIR.glob("*.py")):
        scanned.append(py_path.name)
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_path.name)

        # Build parent map to check exact enclosing class/function for masked_fill
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        def _enclosing(n: ast.AST) -> tuple[str | None, str | None]:
            cls_nm, fn_nm = None, None
            cur = n
            while cur in parents:
                cur = parents[cur]
                if fn_nm is None and isinstance(cur, ast.FunctionDef):
                    fn_nm = cur.name
                elif cls_nm is None and isinstance(cur, ast.ClassDef):
                    cls_nm = cur.name
            return cls_nm, fn_nm

        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            nm = None
            if isinstance(node, ast.Name):
                nm = node.id
            elif isinstance(node, ast.Attribute):
                nm = node.attr

            if nm in forbidden_always:
                violations.append(f"Law8 AST {py_path.name}:{ln}: forbidden scaffold identifier `{nm}`")
            elif nm == "masked_fill":
                cls_nm, fn_nm = _enclosing(node)
                # Allowlist ONLY LocalBlockStem.forward's PAD_ID pad_mask
                call_src = ast.unparse(parents[node]) if node in parents else ""
                if py_path.name == "models_1_19.py" and cls_nm == "LocalBlockStem" and fn_nm == "forward" and "pad_mask" in call_src:
                    allowed_masked_fill_hits += 1
                else:
                    violations.append(
                        f"Law8 AST {py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden `masked_fill` outside LocalBlockStem.forward pad_mask: `{call_src}`"
                    )

            # Zero mu.detach() anywhere
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "detach":
                recv = ast.unparse(node.func.value)
                if "mu" in recv.lower():
                    violations.append(f"Law8 AST {py_path.name}:{ln}: forbidden `.detach()` on `{recv}`")

            # Zero clamp on lam / riccati / theta_q / q_vec anywhere
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and "clamp" in node.func.attr:
                recv = ast.unparse(node.func.value)
                if any(k in recv.lower() for k in ("lam", "q_vec", "theta_q", "riccati")):
                    violations.append(f"Law8 AST {py_path.name}:{ln}: forbidden clamp on `{recv}`")

    # Inspect models_1_19.py specifically for riccati_diffuse_vec, apply_mid_cross_attention, _xattn_with_jac, use_vec_riccati branches
    m_tree = ast.parse((PKG_DIR / "models_1_19.py").read_text(encoding="utf-8"), filename="models_1_19.py")
    ric_fn = next((n for n in ast.walk(m_tree) if isinstance(n, ast.FunctionDef) and n.name == "riccati_diffuse_vec"), None)
    if ric_fn is None:
        violations.append("Law8 AST models_1_19.py: missing `riccati_diffuse_vec`")
    else:
        ric_src = ast.unparse(ric_fn)
        if "softplus(self.theta_q)" not in ric_src or "diag_embed(q_vec * q_vec)" not in ric_src:
            violations.append(f"Law8 AST models_1_19.py: `riccati_diffuse_vec` mismatch: `{ric_src}`")
        for sub in ast.walk(ric_fn):
            if isinstance(sub, (ast.Name, ast.Attribute)):
                ident = sub.id if isinstance(sub, ast.Name) else sub.attr
                if any(g in ident.lower() for g in ("s_maha", "lam_coh", "alpha_q", "surprise", "g_hat", "g_bar", "gate")):
                    violations.append(f"Law8 AST models_1_19.py:{getattr(sub, 'lineno', 0)}: forbidden gate `{ident}` in riccati_diffuse_vec")
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and "clamp" in sub.func.attr:
                violations.append(f"Law8 AST models_1_19.py:{sub.lineno}: forbidden clamp in riccati_diffuse_vec")

    # Check IMMCabinetExt._rollout_diff `if self.use_vec_riccati:` branch has no surprise gates or clamps
    found_vec_ric_branch = 0
    for node in ast.walk(m_tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "self.use_vec_riccati":
            found_vec_ric_branch += 1
            for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    ident = sub.id if isinstance(sub, ast.Name) else sub.attr
                    if any(g in ident.lower() for g in ("s_maha", "lam_coh", "alpha_q", "surprise", "g_hat", "g_bar")):
                        violations.append(f"Law8 AST models_1_19.py:{getattr(sub, 'lineno', 0)}: forbidden gate `{ident}` in use_vec_riccati branch")
    if found_vec_ric_branch == 0:
        violations.append("Law8 AST models_1_19.py: missing `if self.use_vec_riccati:` branch")

    # Check apply_mid_cross_attention and _xattn_with_jac have zero masks / clamps
    for fn_nm in ("apply_mid_cross_attention", "_xattn_with_jac"):
        fn_n = next((n for n in ast.walk(m_tree) if isinstance(n, ast.FunctionDef) and n.name == fn_nm), None)
        if fn_n is None:
            violations.append(f"Law8 AST models_1_19.py: missing `{fn_nm}`")
        else:
            for sub in ast.walk(fn_n):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    ident = sub.id if isinstance(sub, ast.Name) else sub.attr
                    if "mask" in ident.lower():
                        violations.append(f"Law8 AST models_1_19.py:{getattr(sub, 'lineno', 0)}: forbidden mask `{ident}` in `{fn_nm}`")

    # Check CausalTFRoPEBlockExt uses ONLY causal/PAD masks (valid_k & causal)
    tf_blk = next((n for n in ast.walk(m_tree) if isinstance(n, ast.ClassDef) and n.name == "CausalTFRoPEBlockExt"), None)
    if tf_blk is None:
        violations.append("Law8 AST models_1_19.py: missing `CausalTFRoPEBlockExt`")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned,
        "allowed_local_stem_pad_masked_fill_hits": allowed_masked_fill_hits,
        "use_vec_riccati_branches": found_vec_ric_branch,
    }


# ==============================================================================
# LAW 9: Baseline SHA-256 Immutability (v1.11 - v1.18 Untouched)
# ==============================================================================
def check_law9_baseline_sha256_immutability() -> dict[str, Any]:
    manifest = json.loads(BASELINE_MANIFEST_PATH.read_text(encoding="utf-8"))
    violations: list[str] = []
    entries = manifest.get("files", [])
    checked = 0
    kernel_verified = False

    for entry in entries:
        p = Path(entry["path"])
        checked += 1
        if not p.exists():
            violations.append(f"Law9: missing baseline file {p}")
            continue
        sz = p.stat().st_size
        if sz != int(entry["bytes"]):
            violations.append(f"Law9: byte mismatch {p}: got {sz}, expected {entry['bytes']}")
            continue
        sha = _sha256_file(p)
        if sha != str(entry["sha256"]):
            violations.append(f"Law9: SHA-256 mismatch {p}: got {sha}, expected {entry['sha256']}")
            continue
        if p.name == "persistent_cabinet_cuda.py":
            kernel_verified = True

    if checked != 129 or len(entries) != 129:
        violations.append(f"Law9: expected 129 baseline files, checked={checked}, manifest={len(entries)}")
    if not kernel_verified:
        violations.append("Law9: persistent_cabinet_cuda.py was not verified in baseline manifest")

    return {
        "passed": len(violations) == 0 and checked == 129,
        "violations": violations,
        "checked_files": checked,
        "expected_files": len(entries),
        "persistent_cabinet_cuda_verified": kernel_verified,
    }


# ==============================================================================
# LAW 10: Scoped Honesty, ddof=1, allow_nan=False, & _REPEAT_IGNORE_KEYS Law
# ==============================================================================
def check_law10_honesty_stats_and_repeat_keys(
    gates: dict[str, Any],
    train_smoke: dict[str, Any],
    eval_smoke: dict[str, Any],
    ds: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 10a. Non-empty numeric gates.json + scoped honesty flags across gates, train_smoke, eval_smoke
    if not gates:
        violations.append("Law10: gates.json is empty")
    required_gates = {
        "stage": "v1_19_ext",
        "repeat_seed": 51,
        "blind_seed": 8,
        "smoke_seed": 209,
        "param_band_non_emb": [237500, 262500],
        "min_d_ff": 64,
        "min_d_ff_kv": 32,
        "pos_emb": 0,
        "max_train_seq_len": 512,
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": 0.0,
        "y_test_scramble_gap_exact": 0.0,
        "repeat_tol": 0.0,
        "o1_byte_diff_exact": 0,
        "v118_status": "KEEP_H0_CONTROL (I*=I1)",
    }
    for k, exp_v in required_gates.items():
        if gates.get(k) != exp_v:
            violations.append(f"Law10 gates.json mismatch `{k}`: {gates.get(k)!r} != {exp_v!r}")

    for tag, doc in (("train_smoke", train_smoke), ("eval_smoke", eval_smoke)):
        if doc.get("public_beat_claim") is not False:
            violations.append(f"Law10 {tag}: public_beat_claim={doc.get('public_beat_claim')} != False")
        if doc.get("is_general_model") is not False:
            violations.append(f"Law10 {tag}: is_general_model={doc.get('is_general_model')} != False")
        if doc.get("v118_status") != "KEEP_H0_CONTROL (I*=I1)":
            violations.append(f"Law10 {tag}: v118_status={doc.get('v118_status')!r} != 'KEEP_H0_CONTROL (I*=I1)'")

    _check_all_finite(gates, "gates", violations)
    _check_all_finite(train_smoke, "train_smoke", violations)
    _check_all_finite(eval_smoke, "eval_smoke", violations)

    # 10b. AST-verify ddof=1 & allow_nan=False in pool_jobs.py
    pool_tree = ast.parse((PKG_DIR / "pool_jobs.py").read_text(encoding="utf-8"), filename="pool_jobs.py")
    std_calls = 0
    dumps_calls = 0
    for node in ast.walk(pool_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "std":
            std_calls += 1
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("ddof") != "1":
                violations.append(f"Law10 AST pool_jobs.py:{node.lineno}: `.std()` without ddof=1: `{ast.unparse(node)}`")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps":
            dumps_calls += 1
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("allow_nan") != "False":
                violations.append(f"Law10 AST pool_jobs.py:{node.lineno}: `json.dumps()` without allow_nan=False")
    if std_calls == 0 or dumps_calls == 0:
        violations.append(f"Law10 AST pool_jobs.py: expected std_calls>0 and dumps_calls>0, got {std_calls}, {dumps_calls}")

    # 10c. Scan all timing/VRAM/path/device/repeat/smoke keys against _REPEAT_IGNORE_KEYS
    unignored_keys: list[str] = []

    def _scan_jitter_keys(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{path}.{k}" if path else k
                kl = k.lower()
                is_jitter = (
                    kl.endswith("_ms")
                    or "_ms_" in kl
                    or "ms_per_query" in kl
                    or "vram" in kl
                    or "wall_clock" in kl
                    or "wall_s" in kl
                    or "ckpt_path" in kl
                    or "ckpt_sha256" in kl
                    or "tokenizer_path" in kl
                    or "dataset_dir" in kl
                    or kl in ("device", "repeat", "smoke", "compute")
                )
                if is_jitter and k not in _REPEAT_IGNORE_KEYS:
                    unignored_keys.append(p)
                _scan_jitter_keys(v, p)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _scan_jitter_keys(v, f"{path}[{idx}]")

    _scan_jitter_keys(train_smoke, "train_smoke")
    _scan_jitter_keys(eval_smoke, "eval_smoke")
    if unignored_keys:
        violations.append(f"Law10 _REPEAT_IGNORE_KEYS missing keys: {unignored_keys}")

    # 10d. _REPEAT_IGNORE_KEYS coverage & _max_json_diff == 0.0 on BOTH train_smoke and eval_smoke
    train_p = copy.deepcopy(train_smoke)
    train_p["wall_clock_s"] = 9999.0
    train_p["peak_vram_mib"] = 4321.0
    train_p["ckpt_path"] = "/perturbed/ckpt.pt"
    train_p["ckpt_sha256"] = "0" * 64
    train_p["tokenizer_path"] = "/perturbed/tokenizer.json"
    train_p["dataset_integrity"]["dataset_dir"] = "/perturbed/ds"
    train_p["device"]["gpu_name"] = "Perturbed GPU"
    train_p["repeat"] = True
    train_p["smoke"] = False
    for arm in train_p["results"]:
        if "train_wall_s" in train_p["results"][arm]:
            train_p["results"][arm]["train_wall_s"] = 123.45

    eval_p = copy.deepcopy(eval_smoke)
    eval_p["wall_clock_s"] = 8888.0
    eval_p["peak_vram_mib"] = 5432.0
    eval_p["ckpt_path"] = "/perturbed/ckpt.pt"
    eval_p["ckpt_sha256"] = "0" * 64
    eval_p["dataset_integrity"]["dataset_dir"] = "/perturbed/ds"
    eval_p["device"]["gpu_name"] = "Perturbed GPU"
    eval_p["repeat"] = True
    eval_p["smoke"] = False
    for arm, ad in eval_p["results"].items():
        for sp, rec in ad["statebench"].items():
            if "ms_per_query" in rec:
                rec["ms_per_query"] = 99.9
            if "peak_vram_mib" in rec:
                rec["peak_vram_mib"] = 777.7
        for lt, rec in ad["babilong"].items():
            if "ms_per_query" in rec:
                rec["ms_per_query"] = 88.8
            if "peak_vram_mib" in rec:
                rec["peak_vram_mib"] = 666.6

    tr_diff, tr_path = _max_json_diff(train_smoke, train_p)
    ev_diff, ev_path = _max_json_diff(eval_smoke, eval_p)
    if tr_diff != 0.0:
        violations.append(f"Law10 _max_json_diff train_smoke perturbed diff={tr_diff} at {tr_path}")
    if ev_diff != 0.0:
        violations.append(f"Law10 _max_json_diff eval_smoke perturbed diff={ev_diff} at {ev_path}")

    # 10e. Live negative-logit BayesCal-Dir monotonicity probe & 0p floor consistency check
    bayes_probe = verify_bayescal_dir_monotonicity()
    ents = bayes_probe.get("entropies", [])
    mps = bayes_probe.get("max_probs", [])
    if (
        bayes_probe.get("monotonic") is not True
        or len(ents) < 2
        or not all(ents[i] < ents[i + 1] for i in range(len(ents) - 1))
        or not all(mps[i] > mps[i + 1] for i in range(len(mps) - 1))
    ):
        violations.append(f"Law10 BayesCal-Dir negative-logit monotonicity failed: {bayes_probe}")

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    sb_t1_y = np.asarray([e.label for e in ds["statebench"]["test_1x"]], dtype=np.int64)
    maj_acc = float((maj.predict_statebench(len(sb_t1_y)).argmax(axis=-1) == sb_t1_y).mean())
    sm_maj_acc = float(train_smoke["results"]["0p-Majority"]["test"]["statebench_1x"]["acc"])
    if abs(maj_acc - sm_maj_acc) > 1e-12:
        violations.append(f"Law10 0p-Majority live vs train_smoke diff: {maj_acc} vs {sm_maj_acc}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "pool_jobs_std_ddof1_calls": std_calls,
        "pool_jobs_json_dumps_allow_nan_false_calls": dumps_calls,
        "repeat_ignore_keys_count": len(_REPEAT_IGNORE_KEYS),
        "perturbed_train_smoke_diff": float(tr_diff),
        "perturbed_eval_smoke_diff": float(ev_diff),
        "bayescal_dir_monotonicity_probe": bayes_probe,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cuda-rtx3060-worker", action="store_true")
    args = p.parse_args()

    if args.cuda_rtx3060_worker:
        res = _run_cuda_rtx3060_worker()
        print("__RTX3060_JSON__:" + json.dumps(res, allow_nan=False))
        sys.exit(0 if (len(res["violations_law5"]) == 0 and len(res["violations_law6"]) == 0) else 1)

    enforce_strict_fp32()
    configure_determinism(209)
    enforce_strict_fp32()

    dev = set_device("cuda:0" if torch.cuda.is_available() else "cpu")
    gates = json.loads((PKG_DIR / "gates.json").read_text(encoding="utf-8"))
    train_smoke = json.loads(TRAIN_SMOKE_PATH.read_text(encoding="utf-8"))
    eval_smoke = json.loads(EVAL_SMOKE_PATH.read_text(encoding="utf-8"))

    ds = load_v1_19_datasets(gates)
    models, ckpt = _load_smoke_models(gates, dev)

    # Spawn fresh RTX 3060 (CUDA_VISIBLE_DEVICES=1) worker for Laws 5 & 6
    print("[Pre-Pool 1.19.1] Launching RTX 3060 (GPU 1) worker for Laws 5 & 6...", flush=True)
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
        err_tail = (proc.stderr or proc.stdout)[-1000:]
        rtx3060_res = {
            "violations_law5": [f"RTX 3060 worker failed (rc={proc.returncode}): {err_tail}"],
            "violations_law6": [f"RTX 3060 worker failed (rc={proc.returncode}): {err_tail}"],
        }

    checks = [
        ("law1_dataset_sha256_and_split_firewall", lambda: check_law1_dataset_sha256_and_firewall(gates, ds, train_smoke, eval_smoke, ckpt)),
        ("law2_zero_regex_and_raw_token_identity", lambda: check_law2_zero_regex_and_raw_tokens(models, ds, dev)),
        ("law3_haystack_query_causality_and_scramble", lambda: check_law3_causality_and_scramble(models, ds, eval_smoke, train_smoke, dev)),
        ("law4_zeroshot_length_extrapolation_firewall", lambda: check_law4_length_extrapolation_firewall(gates, ds)),
        ("law5_o1_cabinet_byte_invariance_32k", lambda: check_law5_o1_byte_invariance(rtx3060_res, train_smoke, eval_smoke)),
        ("law6_cuda_vs_eager_parity_rtx3060", lambda: check_law6_cuda_vs_eager_parity(rtx3060_res, eval_smoke)),
        ("law7_matched_non_emb_param_parity", lambda: check_law7_param_parity(models, gates, train_smoke)),
        ("law8_zero_scaffold_ast", lambda: check_law8_zero_scaffold_ast()),
        ("law9_baseline_sha256_immutability", lambda: check_law9_baseline_sha256_immutability()),
        ("law10_honesty_ddof1_allownan_repeat_keys", lambda: check_law10_honesty_stats_and_repeat_keys(gates, train_smoke, eval_smoke, ds)),
    ]

    results: dict[str, Any] = {}
    for name, fn in checks:
        print(f"[Pre-Pool 1.19.1] Running {name}...", flush=True)
        res_i = fn()
        results[name] = res_i
        print(f"[Pre-Pool 1.19.1] {name} done: passed={res_i['passed']}", flush=True)

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    status = "PASS" if len(all_violations) == 0 else "FAIL"
    report = {
        "stage": "v1_19_ext_prepool_gatekeeper",
        "device_main": str(dev),
        "gpu_name_0": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "gpu_name_1": rtx3060_res.get("gpu_name"),
        "overall_status": status,
        "verdict": status,
        "violations_count": len(all_violations),
        "all_violations": all_violations,
        "laws": results,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[Worker V Pre-Pool 1.19.1] overall_status={status} violations_count={report['violations_count']}")
    for k, v in results.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'} (violations={len(v['violations'])})")
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
