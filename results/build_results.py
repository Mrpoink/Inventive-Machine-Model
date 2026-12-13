#!/usr/bin/env python3
"""Deterministic builder for the public IMM experimental results dataset.

Uses only Python 3 standard library modules. Reads recorded JSON artifacts from
canonical repo-relative paths (`public/data/`, `docs/`) and finalized versioned
worktrees (including `v1.26*`, `v1.27*`, `v1.28*`, `v1.29*`, `v1.30*`, `v1.31*`, `v1.32*`, `v1.33*`, `v1.34*`, `v1.35*`, and `v1.36*`), deduplicating canonical
paths and emitting strictly sanitized, tidy CSV tables in `results/`.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

SUMMARY_COLUMNS = [
    "stage",
    "campaign_version",
    "benchmark",
    "split",
    "model_variant",
    "architecture_family",
    "is_imm",
    "gate_status",
    "n_seeds",
    "active_params",
    "total_params",
    "embedding_params",
    "o1_state_bytes",
    "primary_score",
    "primary_score_sd",
    "secondary_score",
    "secondary_score_sd",
    "nll_or_loss",
    "nll_or_loss_sd",
    "cal_nll",
    "cal_nll_sd",
    "ece_15",
    "beta_diff",
    "beta_diff_sd",
    "auroc",
    "latency_ms",
    "memory_mb",
    "p_value_wilcoxon",
    "source_path",
]

SEED_COLUMNS = [
    "seed",
    "is_repeat",
    "stage",
    "campaign_version",
    "benchmark",
    "split",
    "model_variant",
    "architecture_family",
    "is_imm",
    "block_size",
    "active_params",
    "o1_state_bytes",
    "accuracy",
    "nll_or_loss",
    "cal_nll",
    "ece_15",
    "beta_fact",
    "beta_distractor",
    "beta_diff",
    "latency_ms",
    "memory_mb",
    "source_path",
]

KERNEL_COLUMNS = [
    "campaign_version",
    "kernel_name",
    "model_variant",
    "tier",
    "device_label",
    "compute_cap",
    "precision_mode",
    "block_size",
    "batch_size",
    "seq_len_tokens",
    "n_blocks",
    "h_cab",
    "l_cab",
    "active_params",
    "o1_state_bytes",
    "latency_ms",
    "speedup_vs_baseline",
    "memory_mb",
    "bwd_smem_bytes",
    "max_fwd_diff",
    "max_rel_grad_err",
    "min_cos",
    "repeat_diff",
    "parity_pass",
    "source_path",
]

TRAINING_DYNAMICS_COLUMNS = [
    "campaign_version",
    "regime",
    "benchmark",
    "tier",
    "seed",
    "model_variant",
    "epoch",
    "is_final_epoch",
    "train_loss",
    "val_loss",
    "val_acc",
    "val_0k_acc",
    "val_s1",
    "val_s2",
    "val_s3",
    "val_s4",
    "corpus_dead_slots_frac",
    "per_trace_active_slots_mean",
    "a_fact_mean",
    "a_distractor_mean",
    "a_diff",
    "w_kv_mean",
    "gamma_rot_mean",
    "pointer_step_rad_mean",
    "rho_ptr_mean",
    "kappa_ptr_mean",
    "occ_total_mean",
    "occ_max_slot_mean",
    "c_marshal_mean",
    "kappa_marshal_mean",
    "gamma_vip_mean",
    "b_open_mean",
    "backpressure_p_mean",
    "vip_score_fact_mean",
    "vip_score_distractor_mean",
    "eta_vip_mean",
    "b_bar_mean",
    "bar_sink_share_fact_mean",
    "bar_sink_share_distractor_mean",
    "turnover_delta_mean",
    "kv_to_lie_coupling_rms",
    "rms_lie_out",
    "rms_kv_out",
    "lie_to_kv_rms_ratio",
    "alpha_kv_mean",
    "min_eig_lambda",
    "grad_rms_lie_monoid",
    "grad_rms_iekf_theta_q",
    "grad_rms_kv_wk",
    "grad_rms_kv_wv",
    "grad_rms_gate_a",
    "grad_rms_kv2lie",
    "grad_rms_marshal_vip",
    "lie_to_kv_wk_grad_ratio",
    "source_path",
]

FAILURE_FORENSICS_COLUMNS = [
    "campaign_version",
    "revision",
    "probe_id",
    "regime",
    "tier",
    "model_variant",
    "device_label",
    "gate_passed",
    "funnel_decision",
    "metric_name",
    "metric_value",
    "gate_threshold",
    "primary_failure_mode",
    "write_slot_entropy_norm",
    "read_slot_entropy_norm",
    "max_slot_write_share",
    "corpus_dead_slots_frac",
    "dead_slots_frac",
    "per_trace_active_slots_mean",
    "key_offdiag_cos_rms",
    "n_total",
    "n_errors",
    "err_recency_trap_frac",
    "err_majority_collapse_frac",
    "err_write_retention_miss_frac",
    "err_read_composition_miss_frac",
    "err_unwritten_or_evicted_frac",
    "err_slot_collision_smear_frac",
    "err_isolated_readout_miss_frac",
    "a_fact_mean",
    "a_distractor_mean",
    "a_diff",
    "w_kv_mean",
    "gamma_rot_mean",
    "pointer_step_rad_mean",
    "rho_ptr_mean",
    "kappa_ptr_mean",
    "occ_total_mean",
    "occ_max_slot_mean",
    "c_marshal_mean",
    "kappa_marshal_mean",
    "gamma_vip_mean",
    "b_open_mean",
    "backpressure_p_mean",
    "vip_score_fact_mean",
    "vip_score_distractor_mean",
    "eta_vip_mean",
    "b_bar_mean",
    "bar_sink_share_fact_mean",
    "bar_sink_share_distractor_mean",
    "turnover_delta_mean",
    "kv_to_lie_coupling_rms",
    "rms_lie_out",
    "rms_kv_out",
    "lie_to_kv_rms_ratio",
    "alpha_kv_mean",
    "min_eig_lambda",
    "wall_clock_s",
    "source_path",
]

FORBIDDEN_SUBSTRINGS = tuple(
    bytes.fromhex(h).decode("ascii")
    for h in (
        "2f686f6d652f",
        "6d72706f696e6b",
        "2e67656d696e69",
        "2f73637261746368",
    )
)


def discover_roots() -> list[Path]:
    """Return search roots in priority order across repo root and finalized worktrees."""
    roots: list[Path] = [REPO_ROOT]
    wt_dir = REPO_ROOT / ".worktrees"
    if wt_dir.is_dir():
        worktrees = sorted(
            (
                p
                for p in wt_dir.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            ),
            key=lambda p: p.name,
            reverse=True,
        )
        roots.extend(worktrees)
    return roots


SEARCH_ROOTS = discover_roots()


def resolve_rel(rel_path: str) -> Path | None:
    """Resolve a canonical repo-relative path across repo root and completed worktrees."""
    for base in SEARCH_ROOTS:
        candidate = base / rel_path
        if candidate.is_file():
            return candidate
    return None


def load_json_rel(rel_path: str) -> dict[str, Any] | list[Any] | None:
    """Load JSON from a canonical repo-relative path if present."""
    p = resolve_rel(rel_path)
    if p is None:
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_latest_ledger() -> dict[str, Any]:
    """Load the most complete docs/experiment-ledger.json across search roots."""
    best: dict[str, Any] | None = None
    best_count = -1
    for base in SEARCH_ROOTS:
        p = base / "docs/experiment-ledger.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        n_campaigns = data.get("counts", {}).get("campaigns", 0)
        if n_campaigns > best_count:
            best = data
            best_count = n_campaigns
    return best or {}


def list_rel_files(rel_dir: str, pattern: str) -> list[str]:
    """List deduplicated canonical repo-relative file paths matching pattern in rel_dir."""
    seen: set[str] = set()
    for base in SEARCH_ROOTS:
        d = base / rel_dir
        if not d.is_dir():
            continue
        for f in d.glob(pattern):
            if f.is_file():
                seen.add(f"{rel_dir}/{f.name}")
    return sorted(seen)


def fmt_num(val: Any) -> str:
    """Format numeric value cleanly without unit suffixes, or 'NA' if missing/non-finite."""
    if val is None or isinstance(val, bool):
        return "NA"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return "NA"
        return repr(val)
    return "NA"


def fmt_int(val: Any) -> str:
    """Format integer value cleanly or 'NA'."""
    if val is None or isinstance(val, bool):
        return "NA"
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return str(int(round(float(val))))
    return "NA"


def fmt_bool(val: Any) -> str:
    """Format boolean as TRUE / FALSE / NA."""
    if val is None:
        return "NA"
    return "TRUE" if bool(val) else "FALSE"


def fmt_str(val: Any) -> str:
    """Format string cleanly, replacing empty/None with NA."""
    if val is None:
        return "NA"
    s = str(val).strip()
    return s if s else "NA"


def normalize_device(name: Any) -> str:
    """Normalize hardware device name without hostnames."""
    if not name:
        return "NA"
    s = str(name).strip()
    if "5070" in s:
        return "RTX_5070"
    if "3060" in s:
        return "RTX_3060"
    if s.lower() == "cpu":
        return "CPU"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return cleaned or "NA"


def classify_model(variant: str) -> tuple[str, bool]:
    """Return (architecture_family, is_imm) for a model variant name."""
    v = variant.strip()
    vl = v.lower()
    if v.startswith("0p-") or v.startswith("0p_") or "zeroparam" in vl or "majority" in vl or "lastmention" in vl or "actionmarginal" in vl or "lexical" in vl or "actionstep" in vl or "marginal" in vl:
        return "ZeroParam", False
    if "oracle" in vl:
        return "Oracle", False
    if "causaltf" in vl or vl == "tf":
        return "CausalTF", False
    if "gateddeltanet" in vl or "deltanet" in vl or "gdn" in vl or vl == "gated_deltanet":
        if "qwen3" in vl:
            return "Qwen3_GDN", False
        return "GatedDeltaNet", False
    if "ttt" in vl:
        return "TTT", False
    if "qwen3" in vl:
        if "imm" in vl or "t4n7" in vl:
            return "Qwen3_IMM", True
        return "Qwen3_Baseline", False
    if "imm" in vl or "multop" in vl or "obsrls" in vl or "rls" in vl or "zerometa" in vl or vl == "geom" or vl in ("raw", "obs_filtered"):
        return "IMM", True
    if re.match(r"^(T\d+b?|K\d+|M\d+|F\d+|U\d+|G\d+|H\d+|I\d+|J\d+|N\d+)(\+.*)?$", v):
        return "IMM", True
    if re.match(r"^(fast_|ref_)?(G\d+|H\d+|I\d+|J\d+)", v):
        return "IMM", True
    if v in ("T4+M0", "T4+M2", "T4+N7", "U1+F0", "U0+F0", "U0+F_best"):
        return "IMM", True
    if "core" in vl and ("v124" in vl or "v125" in vl or "v126" in vl or "v127" in vl or "v128" in vl or "v129" in vl or "v130" in vl or "j2" in vl or "imm" in vl):
        return "IMM", True
    return "Other", False


def build_verdict_map(ledger: dict[str, Any]) -> dict[str, str]:
    """Map campaign version_id and experiment id to standing ledger verdict."""
    vmap: dict[str, str] = {}
    for mod in ledger.get("modules", []):
        for exp in mod.get("experiments", []):
            ver = exp.get("verdict")
            if not ver:
                continue
            eid = exp.get("id")
            vid = exp.get("version_id")
            if eid:
                vmap[eid] = ver
            if vid:
                vmap.setdefault(vid, ver)
    return vmap


def extract_params(p: dict[str, Any] | None) -> tuple[str, str, str]:
    """Extract (active_params, total_params, embedding_params) from a param dict."""
    if not isinstance(p, dict):
        return ("NA", "NA", "NA")
    total = p.get("total")
    emb = p.get("emb")
    non_emb = p.get("non_emb", p.get("active_non_emb", p.get("trainable")))
    active = non_emb if non_emb is not None else p.get("core_inference", total)
    return (fmt_int(active), fmt_int(total), fmt_int(emb))


def make_summary_row(
    *,
    stage: str,
    campaign_version: str,
    benchmark: str,
    split: str,
    model_variant: str,
    gate_status: str,
    source_path: str,
    n_seeds: Any = None,
    active_params: str = "NA",
    total_params: str = "NA",
    embedding_params: str = "NA",
    o1_state_bytes: Any = None,
    primary_score: Any = None,
    primary_score_sd: Any = None,
    secondary_score: Any = None,
    secondary_score_sd: Any = None,
    nll_or_loss: Any = None,
    nll_or_loss_sd: Any = None,
    cal_nll: Any = None,
    cal_nll_sd: Any = None,
    ece_15: Any = None,
    beta_diff: Any = None,
    beta_diff_sd: Any = None,
    auroc: Any = None,
    latency_ms: Any = None,
    memory_mb: Any = None,
    p_value_wilcoxon: Any = None,
) -> dict[str, str]:
    arch, is_imm = classify_model(model_variant)
    return {
        "stage": fmt_str(stage),
        "campaign_version": fmt_str(campaign_version),
        "benchmark": fmt_str(benchmark),
        "split": fmt_str(split),
        "model_variant": fmt_str(model_variant),
        "architecture_family": arch,
        "is_imm": fmt_bool(is_imm),
        "gate_status": fmt_str(gate_status),
        "n_seeds": fmt_int(n_seeds),
        "active_params": active_params,
        "total_params": total_params,
        "embedding_params": embedding_params,
        "o1_state_bytes": fmt_int(o1_state_bytes),
        "primary_score": fmt_num(primary_score),
        "primary_score_sd": fmt_num(primary_score_sd),
        "secondary_score": fmt_num(secondary_score),
        "secondary_score_sd": fmt_num(secondary_score_sd),
        "nll_or_loss": fmt_num(nll_or_loss),
        "nll_or_loss_sd": fmt_num(nll_or_loss_sd),
        "cal_nll": fmt_num(cal_nll),
        "cal_nll_sd": fmt_num(cal_nll_sd),
        "ece_15": fmt_num(ece_15),
        "beta_diff": fmt_num(beta_diff),
        "beta_diff_sd": fmt_num(beta_diff_sd),
        "auroc": fmt_num(auroc),
        "latency_ms": fmt_num(latency_ms),
        "memory_mb": fmt_num(memory_mb),
        "p_value_wilcoxon": fmt_num(p_value_wilcoxon),
        "source_path": source_path,
    }


def collect_summary_rows(verdict_map: dict[str, str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    # 1. Repaired peer-review suites (r1 - r6b)
    repaired_files = [
        ("repaired_r1", "v1.02_repaired", "nonmultiset_world", "public/data/repaired_r1_nonmultiset.json"),
        ("repaired_r2", "v1.03_repaired", "propara", "public/data/repaired_r2_propara.json"),
        ("repaired_r3", "v1.04_repaired", "latent_physics", "public/data/repaired_r3_latent_physics.json"),
        ("repaired_r4", "v1.05_repaired", "fb15k237", "public/data/repaired_r4_fb15k237.json"),
        ("repaired_r5", "v1.07_repaired", "json_schema", "public/data/repaired_r5_json_schema.json"),
        ("repaired_r6a", "v1.08_repaired", "mq_niah", "public/data/repaired_r6a_mq_niah.json"),
        ("repaired_r6b", "v1.08_repaired", "drift_haystack", "public/data/repaired_r6b_drift_haystack.json"),
    ]
    for stg, cver, bmk, rel in repaired_files:
        d = load_json_rel(rel)
        if not isinstance(d, dict):
            continue
        judge = d.get("judge", {})
        verdict = judge.get("verdict", "NA")
        n_seeds = len(d.get("pooled_seeds", []))
        sample_arms = (d.get("pooled_records") or [{}])[0].get("arms", {})
        grouped: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
        for key, val in judge.get("pooled", {}).items():
            if not isinstance(val, dict) or "mean" not in val:
                continue
            parts = key.split(".")
            if parts[0] == "arms" and len(parts) >= 4:
                arm = parts[1]
                metric = parts[-1]
                split = ".".join(parts[2:-1])
                grouped[(arm, split)][metric] = val
            elif len(parts) >= 3:
                arm = parts[1]
                metric = parts[-1]
                split = f"{parts[0]}.{'.'.join(parts[2:-1])}"
                grouped[(arm, split)][metric] = val
        for (arm, split), mdict in sorted(grouped.items()):
            p_info = sample_arms.get(arm, {}).get("params") if isinstance(sample_arms.get(arm), dict) else None
            ap, tp, ep = extract_params(p_info)
            prim = mdict.get("acc") or mdict.get("hard_next") or mdict.get("filt_top1") or mdict.get("s2_state_acc") or mdict.get("e2e_true_json_exact")
            sec = mdict.get("filt_top5") or mdict.get("exact_seq_acc") or mdict.get("macro_f1") or mdict.get("schema_match_rate")
            nll = mdict.get("nll") or mdict.get("raw_nll")
            cnll = mdict.get("cal_nll")
            lat = mdict.get("eval_ms")
            if prim is None and cnll is None and nll is None:
                continue
            rows.append(
                make_summary_row(
                    stage=stg,
                    campaign_version=cver,
                    benchmark=bmk,
                    split=split,
                    model_variant=arm,
                    gate_status=verdict,
                    source_path=rel,
                    n_seeds=n_seeds,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    primary_score=(prim or {}).get("mean"),
                    primary_score_sd=(prim or {}).get("std"),
                    secondary_score=(sec or {}).get("mean"),
                    secondary_score_sd=(sec or {}).get("std"),
                    nll_or_loss=(nll or {}).get("mean"),
                    nll_or_loss_sd=(nll or {}).get("std"),
                    cal_nll=(cnll or {}).get("mean"),
                    cal_nll_sd=(cnll or {}).get("std"),
                    latency_ms=(lat or {}).get("mean"),
                )
            )

    # 2. Stage 8b, 10a, 10b
    s8b_rel = "docs/stage8b-drift-haystack-numbers.json"
    d8b = load_json_rel(s8b_rel)
    if isinstance(d8b, dict):
        verdict_8b = verdict_map.get("stage8b-drift-haystack-routing", "VOID")
        n_seeds_8b = len(d8b.get("seeds", []))
        p8b = d8b.get("params", {})
        p1 = d8b.get("pooled", {}).get("protocol1", {})
        for split_k, arms_d in sorted(p1.items()):
            if not isinstance(arms_d, dict):
                continue
            for arm, slices_d in sorted(arms_d.items()):
                if not isinstance(slices_d, dict) or arm == "surprise_diagnostics":
                    continue
                for sl_name, m in sorted(slices_d.items()):
                    if not isinstance(m, dict) or "acc" not in m:
                        continue
                    ap, tp, ep = extract_params(p8b.get(arm))
                    rows.append(
                        make_summary_row(
                            stage="stage8b",
                            campaign_version="v1.08",
                            benchmark="drift_haystack_p1",
                            split=f"{split_k}.{sl_name}",
                            model_variant=arm,
                            gate_status=verdict_8b,
                            source_path=s8b_rel,
                            n_seeds=n_seeds_8b,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=m.get("acc") if isinstance(m.get("acc"), (int, float)) else (m.get("acc") or {}).get("mean"),
                            primary_score_sd=m.get("acc_std") if isinstance(m.get("acc_std"), (int, float)) else (m.get("acc") or {}).get("std"),
                            nll_or_loss=m.get("nll") if isinstance(m.get("nll"), (int, float)) else (m.get("nll") or {}).get("mean"),
                            nll_or_loss_sd=m.get("nll_std") if isinstance(m.get("nll_std"), (int, float)) else (m.get("nll") or {}).get("std"),
                        )
                    )

    s10a_rel = "docs/stage10a-numbers.json"
    d10a = load_json_rel(s10a_rel)
    if isinstance(d10a, dict):
        verdict_10a = verdict_map.get("1.10:1", "PARTIAL")
        n_seeds_10a = d10a.get("n_main_seeds")
        pa = d10a.get("protocol_a_summary", {}).get("arms", {})
        p10a_a = d10a.get("params", {}).get("protocol_a", {})
        for arm, splits_d in sorted(pa.items()):
            ap, tp, ep = extract_params(p10a_a.get(arm))
            for sp_top, sub_d in sorted(splits_d.items()):
                if not isinstance(sub_d, dict):
                    continue
                for sub_k, m in sorted(sub_d.items()):
                    if not isinstance(m, dict) or "acc" not in m:
                        continue
                    acc_d = m.get("acc") or {}
                    nll_d = m.get("nll") or {}
                    cnll_d = m.get("cal_nll") or {}
                    rows.append(
                        make_summary_row(
                            stage="stage10a",
                            campaign_version="v1.10:1",
                            benchmark="wall1_comp_recon_pa",
                            split=f"{sp_top}.{sub_k}",
                            model_variant=arm,
                            gate_status=verdict_10a,
                            source_path=s10a_rel,
                            n_seeds=n_seeds_10a,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=acc_d.get("mean") if isinstance(acc_d, dict) else None,
                            primary_score_sd=acc_d.get("std") if isinstance(acc_d, dict) else None,
                            nll_or_loss=nll_d.get("mean") if isinstance(nll_d, dict) else None,
                            nll_or_loss_sd=nll_d.get("std") if isinstance(nll_d, dict) else None,
                            cal_nll=cnll_d.get("mean") if isinstance(cnll_d, dict) else None,
                            cal_nll_sd=cnll_d.get("std") if isinstance(cnll_d, dict) else None,
                        )
                    )
        pb = d10a.get("protocol_b_summary", {}).get("arms", {})
        p10a_b = d10a.get("params", {}).get("protocol_b", {})
        for arm, splits_d in sorted(pb.items()):
            ap, tp, ep = extract_params(p10a_b.get(arm))
            for sp, m in sorted(splits_d.items()):
                if not isinstance(m, dict) or "acc" not in m:
                    continue
                acc_d = m.get("acc") or {}
                nll_d = m.get("nll") or {}
                rows.append(
                    make_summary_row(
                        stage="stage10a",
                        campaign_version="v1.10:1",
                        benchmark="wall1_comp_recon_pb",
                        split=sp,
                        model_variant=arm,
                        gate_status=verdict_10a,
                        source_path=s10a_rel,
                        n_seeds=n_seeds_10a,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=acc_d.get("mean") if isinstance(acc_d, dict) else None,
                        primary_score_sd=acc_d.get("std") if isinstance(acc_d, dict) else None,
                        nll_or_loss=nll_d.get("mean") if isinstance(nll_d, dict) else None,
                        nll_or_loss_sd=nll_d.get("std") if isinstance(nll_d, dict) else None,
                    )
                )

    s10b_rel = "docs/stage10b-numbers.json"
    d10b = load_json_rel(s10b_rel)
    if isinstance(d10b, dict):
        verdict_10b = verdict_map.get("1.10:2", "FAIL")
        n_seeds_10b = d10b.get("n_main_seeds")
        for arm, m in sorted(d10b.get("task_b1_summary", {}).get("arms", {}).items()):
            pt = m.get("params_trainable")
            ap, tp, ep = (fmt_int(pt), fmt_int(pt), "NA") if pt is not None else extract_params(m.get("params"))
            for sp, acc_k, nll_k, f1_k in [
                ("held", "held_acc", "held_nll", "held_macro_f1"),
                ("seen", "seen_acc", None, None),
                ("held_t_ge_1", "held_t_ge_1_acc", None, None),
                ("held_para2_plus", "held_para2_plus_acc", None, None),
            ]:
                if acc_k in m and isinstance(m[acc_k], dict):
                    rows.append(
                        make_summary_row(
                            stage="stage10b",
                            campaign_version="v1.10:2",
                            benchmark="wall2_propara_b1",
                            split=sp,
                            model_variant=arm,
                            gate_status=verdict_10b,
                            source_path=s10b_rel,
                            n_seeds=n_seeds_10b,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=m[acc_k].get("mean"),
                            primary_score_sd=m[acc_k].get("std"),
                            secondary_score=(m.get(f1_k) or {}).get("mean") if f1_k else None,
                            secondary_score_sd=(m.get(f1_k) or {}).get("std") if f1_k else None,
                            nll_or_loss=(m.get(nll_k) or {}).get("mean") if nll_k else None,
                            nll_or_loss_sd=(m.get(nll_k) or {}).get("std") if nll_k else None,
                        )
                    )
        for arm, m in sorted(d10b.get("task_b2_summary", {}).get("arms", {}).items()):
            pt = m.get("params_trainable")
            ap, tp, ep = (fmt_int(pt), fmt_int(pt), "NA") if pt is not None else extract_params(m.get("params"))
            rows.append(
                make_summary_row(
                    stage="stage10b",
                    campaign_version="v1.10:2",
                    benchmark="wall2_longmemeval_b2",
                    split="overall",
                    model_variant=arm,
                    gate_status=verdict_10b,
                    source_path=s10b_rel,
                    n_seeds=n_seeds_10b,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    primary_score=(m.get("substring_recall") or {}).get("mean"),
                    primary_score_sd=(m.get("substring_recall") or {}).get("std"),
                    secondary_score=(m.get("token_f1") or {}).get("mean"),
                    secondary_score_sd=(m.get("token_f1") or {}).get("std"),
                    latency_ms=(m.get("query_latency_ms") or {}).get("mean"),
                )
            )

    # 3. v1.11:1 baseline stress
    r111 = "docs/v1_11_1-stress-numbers.json"
    d111 = load_json_rel(r111)
    if isinstance(d111, dict):
        verdict = verdict_map.get("1.11:1", "PARTIAL")
        n_seeds = d111.get("n_main_seeds")
        s111_seed = load_json_rel("public/data/v1_11_1_stress/seed_51.json")
        p111 = s111_seed.get("params", {}) if isinstance(s111_seed, dict) else {}
        wx = d111.get("wilcoxon_vs_dn", {})
        for arm, m in sorted(d111.get("summary", {}).items()):
            ap, tp, ep = extract_params(p111.get(arm))
            for sp, mean_k, std_k, p_k in [
                ("S1_all", "S1_all_mean", "S1_all_std", "S1_p"),
                ("S2_all", "S2_all_mean", "S2_all_std", "S2_p"),
                ("S3_ctx", "S3_ctx_mean", "S3_ctx_std", None),
                ("S4_query", "S4_query_mean", "S4_query_std", None),
            ]:
                if mean_k in m:
                    rows.append(
                        make_summary_row(
                            stage="v1_11_1",
                            campaign_version="v1.11:1",
                            benchmark="core_stress",
                            split=sp,
                            model_variant=arm,
                            gate_status=verdict,
                            source_path=r111,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=m.get(mean_k),
                            primary_score_sd=m.get(std_k),
                            ece_15=m.get("ece_overall_mean") if sp == "S1_all" else None,
                            p_value_wilcoxon=wx.get(p_k) if (p_k and "IMM" in arm) else None,
                        )
                    )

    # 4. v1.11:2 prose invention
    r112 = "docs/v1.11.2-prose-numbers.json"
    d112 = load_json_rel(r112)
    if isinstance(d112, dict):
        verdict = verdict_map.get("1.11:2", "FAIL")
        n_seeds = d112.get("n_main_seeds")
        wx112 = d112.get("tasks_p1_p2_summary", {}).get("wilcoxon_imm_vs_rivals", {})
        for arm, m in sorted(d112.get("tasks_p1_p2_summary", {}).get("arms", {}).items()):
            ap, tp, ep = extract_params(m.get("params"))
            for sp in ("p1", "p2"):
                if sp in m and isinstance(m[sp], dict):
                    ta = m[sp].get("text_acc", {})
                    nll = m[sp].get("nll", {})
                    rows.append(
                        make_summary_row(
                            stage="v1_11_2",
                            campaign_version="v1.11:2",
                            benchmark=f"prose_{sp}",
                            split="test",
                            model_variant=arm,
                            gate_status=verdict,
                            source_path=r112,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=ta.get("mean"),
                            primary_score_sd=ta.get("std"),
                            nll_or_loss=nll.get("mean") if isinstance(nll, dict) else None,
                            nll_or_loss_sd=nll.get("std") if isinstance(nll, dict) else None,
                            p_value_wilcoxon=wx112.get(sp) if isinstance(wx112.get(sp), (int, float)) else None,
                        )
                    )
        p3 = d112.get("task_p3_summary", {})
        if p3:
            ap, tp, ep = extract_params(p3.get("params"))
            for sp, acc_k, nll_k in [("overall", "overall_acc", "overall_nll"), ("held", "held_acc", "held_nll")]:
                rows.append(
                    make_summary_row(
                        stage="v1_11_2",
                        campaign_version="v1.11:2",
                        benchmark="propara_p3",
                        split=sp,
                        model_variant="1.11-Qwen3-IMMv2-Hybrid",
                        gate_status=verdict,
                        source_path=r112,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=(p3.get(acc_k) or {}).get("mean"),
                        primary_score_sd=(p3.get(acc_k) or {}).get("std"),
                        secondary_score=(p3.get("held_macro_f1") or {}).get("mean") if sp == "held" else None,
                        secondary_score_sd=(p3.get("held_macro_f1") or {}).get("std") if sp == "held" else None,
                        nll_or_loss=(p3.get(nll_k) or {}).get("mean"),
                        nll_or_loss_sd=(p3.get(nll_k) or {}).get("std"),
                        auroc=(p3.get("mdl_auroc") or {}).get("mean"),
                    )
                )

    # 5. v1.12:1 / v1.12:2 tournament
    r112t = "docs/v1_12-tournament-numbers.json"
    d112t = load_json_rel(r112t)
    if isinstance(d112t, dict):
        n_seeds = d112t.get("n_main_seeds")
        p112 = d112t.get("params", {})
        sb112 = d112t.get("state_bytes_audit", {})
        ver_12_1 = verdict_map.get("1.12:1", "PASS")
        for kname, m in sorted(d112t.get("stage_1_12_1_summary", {}).items()):
            ap, tp, ep = extract_params(p112.get("T0"))
            tc = m.get("test_composite", {})
            vc = m.get("val_composite", {})
            rows.append(
                make_summary_row(
                    stage="v1_12_1",
                    campaign_version="v1.12:1",
                    benchmark="core_knockout",
                    split="test_composite",
                    model_variant=kname,
                    gate_status=ver_12_1,
                    source_path=r112t,
                    n_seeds=n_seeds,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    o1_state_bytes=sb112.get("T0"),
                    primary_score=tc.get("mean"),
                    primary_score_sd=tc.get("std"),
                    secondary_score=vc.get("mean"),
                    secondary_score_sd=vc.get("std"),
                    p_value_wilcoxon=(m.get("vs_baseline") or {}).get("p_two_sided"),
                )
            )
        ver_12_2 = verdict_map.get("1.12:2", "PASS")
        for tname, kmap in sorted(d112t.get("stage_1_12_2_summary", {}).items()):
            ap, tp, ep = extract_params(p112.get(tname))
            for kname, m in sorted(kmap.items()):
                tc = m.get("test_composite", {})
                vc = m.get("val_composite", {})
                rows.append(
                    make_summary_row(
                        stage="v1_12_2",
                        campaign_version="v1.12:2",
                        benchmark="core_trunk_perm",
                        split="test_composite",
                        model_variant=f"{tname}+{kname}",
                        gate_status=ver_12_2,
                        source_path=r112t,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        o1_state_bytes=sb112.get(tname),
                        primary_score=tc.get("mean"),
                        primary_score_sd=tc.get("std"),
                        secondary_score=vc.get("mean"),
                        secondary_score_sd=vc.get("std"),
                        p_value_wilcoxon=(m.get("vs_baseline") or {}).get("p_two_sided"),
                    )
                )

    # 6. v1.12:4 prose verify
    r1124 = "docs/v1.12.4-prose-numbers.json"
    d1124 = load_json_rel(r1124)
    if isinstance(d1124, dict):
        verdict = verdict_map.get("1.12:4", "PARTIAL")
        n_seeds = d1124.get("n_main_seeds")
        ap, tp, ep = extract_params(d1124.get("params"))
        p1p2 = d1124.get("t4n7_p1_p2_summary", {})
        wx = d1124.get("wilcoxon_t4n7_vs_111_2", {})
        for sp in ("p1", "p2"):
            if sp in p1p2:
                ta = p1p2[sp].get("text_acc", {})
                nll = p1p2[sp].get("nll", {})
                rows.append(
                    make_summary_row(
                        stage="v1_12_4",
                        campaign_version="v1.12:4",
                        benchmark=f"prose_{sp}",
                        split="test",
                        model_variant="1.12-Qwen3-T4N7-Hybrid",
                        gate_status=verdict,
                        source_path=r1124,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=ta.get("mean"),
                        primary_score_sd=ta.get("std"),
                        nll_or_loss=nll.get("mean") if isinstance(nll, dict) else None,
                        nll_or_loss_sd=nll.get("std") if isinstance(nll, dict) else None,
                        p_value_wilcoxon=wx.get(f"{sp}_p_two_sided") if isinstance(wx, dict) else None,
                    )
                )
        p3 = d1124.get("t4n7_p3_summary", {})
        if p3:
            for sp, acc_k, nll_k in [("overall", "overall_acc", "overall_nll"), ("held", "held_acc", "held_nll")]:
                rows.append(
                    make_summary_row(
                        stage="v1_12_4",
                        campaign_version="v1.12:4",
                        benchmark="propara_p3",
                        split=sp,
                        model_variant="1.12-Qwen3-T4N7-Hybrid",
                        gate_status=verdict,
                        source_path=r1124,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=(p3.get(acc_k) or {}).get("mean"),
                        primary_score_sd=(p3.get(acc_k) or {}).get("std"),
                        secondary_score=(p3.get("held_macro_f1") or {}).get("mean") if sp == "held" else None,
                        secondary_score_sd=(p3.get("held_macro_f1") or {}).get("std") if sp == "held" else None,
                        nll_or_loss=(p3.get(nll_k) or {}).get("mean"),
                        nll_or_loss_sd=(p3.get(nll_k) or {}).get("std"),
                        auroc=(p3.get("mdl_auroc") or {}).get("mean"),
                    )
                )

    # 7. v1.13:1 / v1.13:2 core refinement
    r113 = "docs/v1_13-core-numbers.json"
    d113 = load_json_rel(r113)
    if isinstance(d113, dict):
        n_seeds = d113.get("n_main_seeds")
        s113_seed = load_json_rel("public/data/v1_13_core_refinement/seed_51.json")
        p113 = s113_seed.get("params", {}) if isinstance(s113_seed, dict) else {}
        sb113 = s113_seed.get("state_bytes_audit", {}) if isinstance(s113_seed, dict) else {}
        ver_13_1 = verdict_map.get("1.13:1", "PARTIAL")
        for mname, m in sorted(d113.get("stage_1_13_1_summary", {}).items()):
            ap, tp, ep = extract_params(p113.get("T4"))
            sb = (sb113.get(f"T4+{mname}") or {}).get("state_bytes_T48")
            tc = m.get("test_composite", {})
            vc = m.get("val_composite", {})
            rows.append(
                make_summary_row(
                    stage="v1_13_1",
                    campaign_version="v1.13:1",
                    benchmark="core_filter_refinement",
                    split="test_composite",
                    model_variant=f"T4+{mname}",
                    gate_status=ver_13_1,
                    source_path=r113,
                    n_seeds=n_seeds,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    o1_state_bytes=sb,
                    primary_score=tc.get("mean"),
                    primary_score_sd=tc.get("std"),
                    secondary_score=vc.get("mean"),
                    secondary_score_sd=vc.get("std"),
                    p_value_wilcoxon=(m.get("vs_t4_m0") or {}).get("p_two_sided"),
                )
            )
        ver_13_2 = verdict_map.get("1.13:2", "PARTIAL")
        for tname, mmap in sorted(d113.get("stage_1_13_2_summary", {}).items()):
            ap, tp, ep = extract_params(p113.get(tname))
            for mkey, m in sorted(mmap.items()):
                tc = m.get("test_composite", {})
                vc = m.get("val_composite", {})
                rows.append(
                    make_summary_row(
                        stage="v1_13_2",
                        campaign_version="v1.13:2",
                        benchmark="core_monoid_trunks",
                        split="test_composite",
                        model_variant=f"{tname}+{mkey}",
                        gate_status=ver_13_2,
                        source_path=r113,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=tc.get("mean"),
                        primary_score_sd=tc.get("std"),
                        secondary_score=vc.get("mean"),
                        secondary_score_sd=vc.get("std"),
                    )
                )

    # 8. v1.13:4 Wu sidecar
    r1134 = "docs/v1.13-wu-sidecar-numbers.json"
    d1134 = load_json_rel(r1134)
    if isinstance(d1134, dict):
        verdict = verdict_map.get("1.13:4", "FAIL")
        n_seeds = d1134.get("n_main_seeds")
        wx = d1134.get("wilcoxon_imm_vs_gdn", {})
        for arm, m in sorted(d1134.get("arms_summary", {}).items()):
            ap, tp, ep = extract_params(m.get("params"))
            for sp, metric_k in [("p1", "text_acc"), ("p2", "text_acc"), ("p4", "consequence_acc")]:
                if sp in m and isinstance(m[sp], dict):
                    sc = m[sp].get(metric_k, {})
                    rows.append(
                        make_summary_row(
                            stage="v1_13_4",
                            campaign_version="v1.13:4",
                            benchmark=f"prose_sidecar_{sp}",
                            split="test",
                            model_variant=arm,
                            gate_status=verdict,
                            source_path=r1134,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=sc.get("mean"),
                            primary_score_sd=sc.get("std"),
                            latency_ms=(m.get("query_latency_ms") or {}).get("mean") if sp == "p1" else None,
                        )
                    )
        p3 = d1134.get("task_p3_summary", {})
        if p3:
            ap, tp, ep = extract_params(p3.get("params"))
            for sp, acc_k, nll_k in [("overall", "overall_acc", None), ("held", "held_acc", "held_nll")]:
                rows.append(
                    make_summary_row(
                        stage="v1_13_4",
                        campaign_version="v1.13:4",
                        benchmark="propara_p3",
                        split=sp,
                        model_variant="1.13-IMM-Sidecar-ProPara",
                        gate_status=verdict,
                        source_path=r1134,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=(p3.get(acc_k) or {}).get("mean"),
                        primary_score_sd=(p3.get(acc_k) or {}).get("std"),
                        secondary_score=(p3.get("held_macro_f1") or {}).get("mean") if sp == "held" else None,
                        secondary_score_sd=(p3.get("held_macro_f1") or {}).get("std") if sp == "held" else None,
                        nll_or_loss=(p3.get(nll_k) or {}).get("mean") if nll_k else None,
                        nll_or_loss_sd=(p3.get(nll_k) or {}).get("std") if nll_k else None,
                        auroc=(p3.get("mdl_auroc") or {}).get("mean"),
                    )
                )

    # 9. v1.14:1..4 native core and hazard
    r114 = "docs/v1.14-native-numbers.json"
    d114 = load_json_rel(r114)
    if isinstance(d114, dict):
        n_seeds = d114.get("n_main_seeds")
        s114_seed = load_json_rel("public/data/v1_14_native/seed_51_core.json")
        p114 = s114_seed.get("params", {}) if isinstance(s114_seed, dict) else {}
        sb114 = s114_seed.get("state_bytes_audit", {}) if isinstance(s114_seed, dict) else {}
        ver_14_2 = verdict_map.get("1.14:2", "PARTIAL")
        haz = d114.get("stage_1_14_1_summary", {})
        auroc_14 = (haz.get("lead1_prefailure_auroc") or {}).get("mean")
        for fname, m in sorted(d114.get("stage_1_14_2_summary", {}).items()):
            ap, tp, ep = extract_params(p114.get("U0"))
            sb = (sb114.get(f"U0+{fname}") or {}).get("T48")
            tc = m.get("test_composite", {})
            vc = m.get("val_composite", {})
            rows.append(
                make_summary_row(
                    stage="v1_14_2",
                    campaign_version="v1.14:2",
                    benchmark="core_cabinet_filters",
                    split="test_composite",
                    model_variant=f"U0+{fname}",
                    gate_status=ver_14_2,
                    source_path=r114,
                    n_seeds=n_seeds,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    o1_state_bytes=sb,
                    primary_score=tc.get("mean"),
                    primary_score_sd=tc.get("std"),
                    secondary_score=vc.get("mean"),
                    secondary_score_sd=vc.get("std"),
                    auroc=auroc_14 if fname == "F0" else None,
                    p_value_wilcoxon=(m.get("vs_u0_f0") or {}).get("p_two_sided"),
                )
            )
        ver_14_3 = verdict_map.get("1.14:3", "PARTIAL")
        for uname, fmap in sorted(d114.get("stage_1_14_3_summary", {}).items()):
            ap, tp, ep = extract_params(p114.get(uname))
            for fkey, m in sorted(fmap.items()):
                tc = m.get("test_composite", {})
                vc = m.get("val_composite", {})
                rows.append(
                    make_summary_row(
                        stage="v1_14_3",
                        campaign_version="v1.14:3",
                        benchmark="core_native_trunks",
                        split="test_composite",
                        model_variant=f"{uname}+{fkey}",
                        gate_status=ver_14_3,
                        source_path=r114,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=tc.get("mean"),
                        primary_score_sd=tc.get("std"),
                        secondary_score=vc.get("mean"),
                        secondary_score_sd=vc.get("std"),
                    )
                )
        for rarm, m in sorted(d114.get("rivals_summary", {}).items()):
            ap, tp, ep = extract_params(p114.get(rarm))
            tc = m.get("test_composite", {})
            rows.append(
                make_summary_row(
                    stage="v1_14_3",
                    campaign_version="v1.14:3",
                    benchmark="core_native_trunks",
                    split="test_composite",
                    model_variant=rarm,
                    gate_status=ver_14_3,
                    source_path=r114,
                    n_seeds=n_seeds,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    primary_score=tc.get("mean"),
                    primary_score_sd=tc.get("std"),
                    p_value_wilcoxon=(m.get("vs_u0_f0") or {}).get("p_two_sided"),
                )
            )
        ver_14_4 = verdict_map.get("1.14:4", "PARTIAL")
        for bud, bmap in sorted(d114.get("stage_1_14_4_summary", {}).get("arms_by_budget", {}).items()):
            for arm, m in sorted(bmap.items()):
                acc_d = m.get("test_acc", m) if isinstance(m, dict) else {}
                rows.append(
                    make_summary_row(
                        stage="v1_14_4",
                        campaign_version="v1.14:4",
                        benchmark="s5_active_query",
                        split=f"budget_{bud}",
                        model_variant=arm,
                        gate_status=ver_14_4,
                        source_path=r114,
                        n_seeds=n_seeds,
                        primary_score=acc_d.get("mean") if isinstance(acc_d, dict) else None,
                        primary_score_sd=acc_d.get("std") if isinstance(acc_d, dict) else None,
                    )
                )

    # 10. v1.15:1..3 diagnostics
    r115 = "docs/v1.15-diagnostics-numbers.json"
    d115 = load_json_rel(r115)
    if isinstance(d115, dict):
        n_seeds = d115.get("n_main_seeds")
        s115_seed = load_json_rel("public/data/v1_15_diagnostics/seed_51.json")
        p115 = s115_seed.get("params", {}) if isinstance(s115_seed, dict) else {}
        ver_15_1 = verdict_map.get("1.15:1", "VERIFIED")
        sb_sum = d115.get("stage_1_15_1_scoreboard_summary", [])
        if isinstance(sb_sum, list):
            for entry in sb_sum:
                if not isinstance(entry, dict):
                    continue
                sl_name = entry.get("slice", "NA")
                for arm, m in sorted(entry.items()):
                    if arm == "slice" or not isinstance(m, dict) or "mean" not in m:
                        continue
                    norm_arm = arm.replace("0p_", "0p-")
                    ap, tp, ep = extract_params(p115.get(norm_arm.split("+")[0]))
                    rows.append(
                        make_summary_row(
                            stage="v1_15_1",
                            campaign_version="v1.15:1",
                            benchmark="bayes_ceiling_scoreboard",
                            split=sl_name,
                            model_variant=norm_arm,
                            gate_status=ver_15_1,
                            source_path=r115,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=m.get("mean"),
                            primary_score_sd=m.get("std"),
                        )
                    )
        ver_15_2 = verdict_map.get("1.15:2", "PARTIAL")
        for tlen, tmap in sorted(d115.get("stage_1_15_2_summary_2A", {}).items()):
            for arm, m in sorted(tmap.get("arms", {}).items()):
                if not isinstance(m, dict):
                    continue
                ov = m.get("overall_acc", {})
                fq = m.get("final_quarter_acc", {})
                if not isinstance(ov, dict) or "mean" not in ov:
                    continue
                rows.append(
                    make_summary_row(
                        stage="v1_15_2",
                        campaign_version="v1.15:2",
                        benchmark="long_horizon_2A",
                        split=f"T_{tlen}",
                        model_variant=arm,
                        gate_status=ver_15_2,
                        source_path=r115,
                        n_seeds=n_seeds,
                        primary_score=ov.get("mean"),
                        primary_score_sd=ov.get("std"),
                        secondary_score=fq.get("mean") if isinstance(fq, dict) else None,
                        secondary_score_sd=fq.get("std") if isinstance(fq, dict) else None,
                    )
                )

    # 11. v1.16, v1.17, v1.18 core & horizon
    for ver_tag, doc_rel, seed_rel, stg_prefix in [
        ("1.16", "docs/v1.16-core-numbers.json", "public/data/v1_16_core/seed_51_core.json", "v1_16"),
        ("1.17", "docs/v1.17-core-numbers.json", "public/data/v1_17_core/seed_51_core.json", "v1_17"),
        ("1.18", "docs/v1.18-core-numbers.json", "public/data/v1_18_core/seed_51_core.json", "v1_18"),
    ]:
        d = load_json_rel(doc_rel)
        if not isinstance(d, dict):
            continue
        ver_core = verdict_map.get(f"{ver_tag}:1", "PARTIAL")
        ver_hor = verdict_map.get(f"{ver_tag}:2", "PARTIAL")
        seed_d = load_json_rel(seed_rel) or {}
        stage_core_key = f"stage_{stg_prefix}_1"
        core_arms = seed_d.get(stage_core_key, {}) if isinstance(seed_d, dict) else {}
        o1_audits = seed_d.get("o1_byte_audits", {}) if isinstance(seed_d, dict) else {}
        post_d = load_json_rel(f"public/data/verify_{stg_prefix}_2_postpool.json") or {}
        n_seeds = 10
        promo = d.get("promotion_gate", {})
        star_arm = promo.get("g_star") or promo.get("h_star") or promo.get("i_star")
        wx_p = promo.get("wilcoxon_p") or promo.get("wilcoxon_p_vs_i0")
        for arm, m in sorted(d.get("arm_summary", {}).items()):
            ap, tp, ep = extract_params((core_arms.get(arm) or {}).get("params"))
            sb_sizes = (o1_audits.get(arm) or {}).get("sizes", {})
            sb = next(iter(sb_sizes.values()), None) if isinstance(sb_sizes, dict) else None
            rows.append(
                make_summary_row(
                    stage=f"{stg_prefix}_1",
                    campaign_version=f"v{ver_tag}:1",
                    benchmark="core_4slice",
                    split="test_composite",
                    model_variant=arm,
                    gate_status=ver_core,
                    source_path=doc_rel,
                    n_seeds=n_seeds,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    o1_state_bytes=sb,
                    primary_score=m.get("test_composite_mean"),
                    primary_score_sd=m.get("test_composite_std"),
                    secondary_score=m.get("val_composite_mean"),
                    secondary_score_sd=m.get("val_composite_std"),
                    p_value_wilcoxon=wx_p if arm == star_arm else None,
                )
            )
            slices_mean = m.get("test_slices_mean", {})
            slices_std = m.get("test_slices_std", {})
            for sl, sl_mean in sorted(slices_mean.items()):
                rows.append(
                    make_summary_row(
                        stage=f"{stg_prefix}_1",
                        campaign_version=f"v{ver_tag}:1",
                        benchmark="core_4slice",
                        split=sl,
                        model_variant=arm,
                        gate_status=ver_core,
                        source_path=doc_rel,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        o1_state_bytes=sb,
                        primary_score=sl_mean,
                        primary_score_sd=slices_std.get(sl) if isinstance(slices_std, dict) else None,
                    )
                )
        # Horizon 2A
        h2a = d.get("horizon_summary", {}).get("audit_2A_summary", {}) if ver_tag != "1.16" else d.get("ext_summary", {}).get("audit_2A_summary", {})
        for tlen, amap in sorted(h2a.items()):
            if not isinstance(amap, dict):
                continue
            for arm, m in sorted(amap.items()):
                if not isinstance(m, dict):
                    continue
                acc_v = m.get("all_acc", m.get("acc_mean", m.get("mean")))
                acc_sd = m.get("all_acc_std", m.get("acc_std", m.get("std")))
                fq_v = m.get("final_quarter_acc")
                if acc_v is None and isinstance(m.get("acc"), dict):
                    acc_v = m["acc"].get("mean")
                    acc_sd = m["acc"].get("std")
                if isinstance(acc_v, dict):
                    acc_sd = acc_v.get("std")
                    acc_v = acc_v.get("mean")
                if isinstance(fq_v, dict):
                    fq_sd = fq_v.get("std")
                    fq_v = fq_v.get("mean")
                else:
                    fq_sd = None
                if acc_v is None:
                    continue
                rows.append(
                    make_summary_row(
                        stage=f"{stg_prefix}_2",
                        campaign_version=f"v{ver_tag}:2",
                        benchmark="audit_2A_stream",
                        split=f"T_{tlen}",
                        model_variant=arm,
                        gate_status=ver_hor,
                        source_path=doc_rel,
                        n_seeds=n_seeds,
                        primary_score=acc_v,
                        primary_score_sd=acc_sd,
                        secondary_score=fq_v,
                        secondary_score_sd=fq_sd,
                    )
                )

    # 12. v1.19 & v1.20 external StateBench & BABILong
    for ver_tag, doc_rel, seed_train_rel, stg_name in [
        ("1.19", "docs/v1.19-ext-numbers.json", "public/data/v1_19_ext/seed_51_train.json", "v1_19_ext"),
        ("1.20", "docs/v1.20-bwd-numbers.json", "public/data/v1_20_bwd/seed_51_train.json", "v1_20_bwd"),
    ]:
        d = load_json_rel(doc_rel)
        if not isinstance(d, dict):
            continue
        verdict_sb = verdict_map.get(f"{ver_tag}:1", verdict_map.get(f"{ver_tag}:3", "PARTIAL"))
        verdict_bb = verdict_map.get(f"{ver_tag}:2", verdict_map.get(f"{ver_tag}:3", "PARTIAL"))
        train_d = load_json_rel(seed_train_rel) or {}
        train_res = train_d.get("results", {}) if isinstance(train_d, dict) else {}
        ev = d.get("eval", {})
        wx = ev.get("wilcoxon_p", {})
        for arm, bmap in sorted(ev.get("arms", {}).items()):
            pc = (train_res.get(arm) or {}).get("param_counts")
            ap, tp, ep = extract_params(pc)
            for bmk, bmk_tag, wx_prefix, ver in [
                ("statebench", "sb", "sb", verdict_sb),
                ("babilong", "bb", "bb", verdict_bb),
            ]:
                for sp, m in sorted(bmap.get(bmk, {}).items()):
                    if not isinstance(m, dict) or "acc" not in m:
                        continue
                    sp_short = sp.replace("test_", "")
                    wx_key = f"{wx_prefix}_{sp}_vs_{arm}"
                    if wx_key not in wx:
                        wx_key = f"{wx_prefix}_{sp_short}_vs_{arm}"
                    rows.append(
                        make_summary_row(
                            stage=stg_name,
                            campaign_version=f"v{ver_tag}",
                            benchmark=bmk,
                            split=sp,
                            model_variant=arm,
                            gate_status=ver,
                            source_path=doc_rel,
                            n_seeds=m.get("n_seeds"),
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            o1_state_bytes=m.get("o1_state_bytes"),
                            primary_score=(m.get("acc") or {}).get("mean"),
                            primary_score_sd=(m.get("acc") or {}).get("std"),
                            nll_or_loss=(m.get("nll") or {}).get("mean"),
                            nll_or_loss_sd=(m.get("nll") or {}).get("std"),
                            cal_nll=(m.get("cal_nll") or {}).get("mean"),
                            cal_nll_sd=(m.get("cal_nll") or {}).get("std"),
                            ece_15=(m.get("ece_15") or {}).get("mean"),
                            latency_ms=(m.get("ms_per_query") or {}).get("mean"),
                            memory_mb=(m.get("peak_vram_mib") or {}).get("mean"),
                            p_value_wilcoxon=wx.get(wx_key),
                        )
                    )

    # 13. v1.21 discrete snap
    r121 = "public/data/v1_21_snap/v1_21_summary.json"
    d121 = load_json_rel(r121)
    if isinstance(d121, dict):
        c21 = d121.get("core_1_21_1", {})
        ver_21_1 = verdict_map.get("1.21:1", "PARTIAL")
        n_core = c21.get("n_seeds")
        bench_32 = d121.get("core_benches", {}).get("core_bench_rtx3060", {}).get("sweep", {}).get("T32_B8", {})
        wx21 = c21.get("wilcoxon_p", {})
        for arm, m in sorted(c21.get("arm_summary", {}).items()):
            pc = (bench_32.get(arm) or {}).get("params")
            ap, tp, ep = extract_params(pc)
            tc = m.get("test_composite", {})
            vc = m.get("val_composite", {})
            rows.append(
                make_summary_row(
                    stage="v1_21_snap",
                    campaign_version="v1.21:1",
                    benchmark="core_4slice",
                    split="test_composite",
                    model_variant=arm,
                    gate_status=ver_21_1,
                    source_path=r121,
                    n_seeds=n_core,
                    active_params=ap,
                    total_params=tp,
                    embedding_params=ep,
                    primary_score=tc.get("mean"),
                    primary_score_sd=tc.get("std"),
                    secondary_score=vc.get("mean"),
                    secondary_score_sd=vc.get("std"),
                    p_value_wilcoxon=wx21.get("j2_vs_j0") if arm == "J2" else (wx21.get("j3_vs_j0") if arm == "J3" else None),
                )
            )
            for sl, sl_mean in sorted(m.get("test_slices_mean", {}).items()):
                rows.append(
                    make_summary_row(
                        stage="v1_21_snap",
                        campaign_version="v1.21:1",
                        benchmark="core_4slice",
                        split=sl,
                        model_variant=arm,
                        gate_status=ver_21_1,
                        source_path=r121,
                        n_seeds=n_core,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        primary_score=sl_mean,
                        primary_score_sd=(m.get("test_slices_std") or {}).get(sl),
                    )
                )
        e21 = d121.get("ext_1_21_2", {})
        ver_21_2 = verdict_map.get("1.21:2", "PARTIAL")
        tr21 = e21.get("train_arms", {})
        ev21 = e21.get("eval", {})
        wx21_ext = ev21.get("wilcoxon_p_vs_snap", {})
        for arm, bmap in sorted(ev21.get("arms", {}).items()):
            pc = (tr21.get(arm) or {}).get("param_counts")
            ap, tp, ep = extract_params(pc)
            for bmk, wx_pre in [("statebench", "sb"), ("babilong", "bb")]:
                for sp, m in sorted(bmap.get(bmk, {}).items()):
                    if not isinstance(m, dict) or "acc" not in m:
                        continue
                    wx_key = f"{wx_pre}_{sp}_vs_{arm}"
                    rows.append(
                        make_summary_row(
                            stage="v1_21_snap",
                            campaign_version="v1.21:2",
                            benchmark=bmk,
                            split=sp,
                            model_variant=arm,
                            gate_status=ver_21_2,
                            source_path=r121,
                            n_seeds=m.get("n_seeds"),
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            o1_state_bytes=m.get("o1_state_bytes"),
                            primary_score=(m.get("acc") or {}).get("mean"),
                            primary_score_sd=(m.get("acc") or {}).get("std"),
                            nll_or_loss=(m.get("nll") or {}).get("mean"),
                            nll_or_loss_sd=(m.get("nll") or {}).get("std"),
                            cal_nll=(m.get("cal_nll") or {}).get("mean"),
                            cal_nll_sd=(m.get("cal_nll") or {}).get("std"),
                            ece_15=(m.get("ece_15") or {}).get("mean"),
                            latency_ms=(m.get("ms_per_query") or {}).get("mean"),
                            memory_mb=(m.get("peak_vram_mib") or {}).get("mean"),
                            p_value_wilcoxon=wx21_ext.get(wx_key),
                        )
                    )

    # 14. v1.22 multiscale 10M scaling
    r122 = "public/data/v1_22_scale/v1_22_summary.json"
    d122 = load_json_rel(r122)
    if isinstance(d122, dict):
        ver_22 = verdict_map.get("1.22:2", "PARTIAL")
        for tier, td in sorted(d122.get("tiers", {}).items()):
            tr = td.get("train_arms", {})
            ev = td.get("eval_arms", {})
            wx22 = td.get("wilcoxon_p_vs_snap", {})
            bdiag = td.get("beta_diagnostic", {})
            for arm, amap in sorted(ev.items()):
                pc = (tr.get(arm) or {}).get("param_counts")
                ap, tp, ep = extract_params(pc)
                bd = bdiag.get(arm, {}).get("beta_diff_fact_minus_dist", {}) if isinstance(bdiag.get(arm), dict) else {}
                for bmk, wx_pre in [("statebench", "sb"), ("babilong", "bb")]:
                    for sp, m in sorted(amap.get(bmk, {}).items()):
                        if not isinstance(m, dict) or "acc" not in m:
                            continue
                        wx_key = f"{wx_pre}_{sp}_vs_{arm}"
                        rows.append(
                            make_summary_row(
                                stage="v1_22_scale",
                                campaign_version="v1.22:2",
                                benchmark=f"{bmk}_{tier}",
                                split=sp,
                                model_variant=arm,
                                gate_status=ver_22,
                                source_path=r122,
                                n_seeds=m.get("n_seeds"),
                                active_params=ap,
                                total_params=tp,
                                embedding_params=ep,
                                o1_state_bytes=m.get("o1_state_bytes"),
                                primary_score=(m.get("acc") or {}).get("mean"),
                                primary_score_sd=(m.get("acc") or {}).get("std"),
                                nll_or_loss=(m.get("nll") or {}).get("mean"),
                                nll_or_loss_sd=(m.get("nll") or {}).get("std"),
                                cal_nll=(m.get("cal_nll") or {}).get("mean"),
                                cal_nll_sd=(m.get("cal_nll") or {}).get("std"),
                                ece_15=(m.get("ece_15") or {}).get("mean"),
                                beta_diff=bd.get("mean") if (bmk == "statebench" and sp == "test_1x") else None,
                                beta_diff_sd=bd.get("std") if (bmk == "statebench" and sp == "test_1x") else None,
                                latency_ms=(m.get("ms_per_query") or {}).get("mean"),
                                memory_mb=(m.get("peak_vram_mib") or {}).get("mean"),
                                p_value_wilcoxon=wx22.get(wx_key),
                            )
                        )
                # Composite long_context_acc and composite_cal_nll per tier
                lc = amap.get("long_context_acc")
                ccn = amap.get("composite_cal_nll")
                if isinstance(lc, dict) and "mean" in lc:
                    rows.append(
                        make_summary_row(
                            stage="v1_22_scale",
                            campaign_version="v1.22:2",
                            benchmark=f"composite_{tier}",
                            split="long_context",
                            model_variant=arm,
                            gate_status=ver_22,
                            source_path=r122,
                            n_seeds=lc.get("n"),
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            primary_score=lc.get("mean"),
                            primary_score_sd=lc.get("std"),
                            cal_nll=ccn.get("mean") if isinstance(ccn, dict) else None,
                            cal_nll_sd=ccn.get("std") if isinstance(ccn, dict) else None,
                            p_value_wilcoxon=wx22.get(f"long_context_vs_{arm}"),
                        )
                    )

    # 15. v1.23, v1.24, v1.25 micropools
    np24 = load_json_rel("public/data/v1_24_stack/napkin_probes_1_24.json") or {}
    np25 = load_json_rel("public/data/v1_25_homotopy/napkin_probes_1_25.json") or {}
    iso24 = (np24.get("probe4_parity_o1_and_32k") or {}).get("iso_params", {})
    iso25 = (np25.get("probe4_parity_o1_and_32k") or {}).get("iso_params", {})

    micropool_specs = [
        ("v1_23_funnel", "v1.23:1", "1.23:1", "public/data/verify_v1_23_1_micropool.json", {}, [
            ("1A", "S_250k", "babilong", "public/data/v1_23_funnel/micro_pool_1A_summary.json"),
            ("1A_d256", "L_4M", "babilong", "public/data/v1_23_funnel/micro_pool_1A_d256_summary.json"),
            ("1B", "S_250k", "babilong", "public/data/v1_23_funnel/micro_pool_1B_summary.json"),
            ("1C", "S_250k", "statebench", "public/data/v1_23_funnel/micro_pool_1C_summary.json"),
        ]),
        ("v1_24_stack", "v1.24:1", "1.24:1", "public/data/verify_v1_24_1_micropool.json", iso24, [
            ("1A", "S_250k", "babilong", "public/data/v1_24_stack/micro_pool_1A_summary.json"),
            ("1B", "L_4M", "babilong", "public/data/v1_24_stack/micro_pool_1B_summary.json"),
            ("1C", "Core_88k", "core_4slice", "public/data/v1_24_stack/micro_pool_1C_summary.json"),
        ]),
        ("v1_25_homotopy", "v1.25:1", "1.25:1", "public/data/verify_v1_25_1_micropool.json", iso25, [
            ("1A", "S_250k", "babilong", "public/data/v1_25_homotopy/micro_pool_1A_summary.json"),
            ("1B", "L_4M", "babilong", "public/data/v1_25_homotopy/micro_pool_1B_summary.json"),
            ("1C", "Core_88k", "core_4slice", "public/data/v1_25_homotopy/micro_pool_1C_summary.json"),
        ]),
    ]
    for stg, cver, vid, vfy_rel, iso_map, pools in micropool_specs:
        verdict = verdict_map.get(vid, "FAIL")
        vfy_d = load_json_rel(vfy_rel) or {}
        o1_pool = (vfy_d.get("integrity_audits") or {}).get("observed_o1_state_bytes_by_pool", {})
        for pool_id, tier_default, bmk_base, rel in pools:
            d = load_json_rel(rel)
            if not isinstance(d, dict):
                continue
            tier = d.get("tier") or tier_default
            n_seeds = d.get("n_seeds")
            wx_map = d.get("exact_wilcoxon_2_10") or d.get("exact_wilcoxon_v123_vs_v122") or {}
            tier_params = iso_map.get(tier, {}) if isinstance(iso_map, dict) else {}
            o1_entry = o1_pool.get(pool_id)
            for arm, am in sorted(d.get("arms", {}).items()):
                ap, tp, ep = extract_params(tier_params.get(arm))
                sb = None
                if isinstance(o1_entry, dict):
                    vals = o1_entry.get(arm)
                    if isinstance(vals, list) and vals:
                        sb = vals[0]
                elif isinstance(o1_entry, list) and o1_entry and classify_model(arm)[1]:
                    sb = o1_entry[0]
                bdiag = am.get("beta_diag_val_short_haystack") or {}
                bd = bdiag.get("beta_diff_fact_minus_dist", {}) if isinstance(bdiag, dict) else {}
                wx_arm = wx_map.get(arm, {}) if isinstance(wx_map.get(arm), dict) else {}
                # Split-level rows (by_split for 1A/1B, or test_slices for 1C)
                if "by_split" in am:
                    for sp, sm in sorted(am["by_split"].items()):
                        acc_d = sm.get("acc", sm) if isinstance(sm, dict) else {}
                        cn_d = sm.get("cal_nll", {}) if isinstance(sm, dict) else {}
                        wx_sp = wx_map.get(sp, {}) if isinstance(wx_map.get(sp), dict) else {}
                        rows.append(
                            make_summary_row(
                                stage=stg,
                                campaign_version=cver,
                                benchmark=f"{bmk_base}_{pool_id}_{tier}",
                                split=sp,
                                model_variant=arm,
                                gate_status=verdict,
                                source_path=rel,
                                n_seeds=n_seeds,
                                active_params=ap,
                                total_params=tp,
                                embedding_params=ep,
                                o1_state_bytes=sb,
                                primary_score=acc_d.get("mean") if isinstance(acc_d, dict) else None,
                                primary_score_sd=acc_d.get("std") if isinstance(acc_d, dict) else None,
                                cal_nll=cn_d.get("mean") if isinstance(cn_d, dict) else None,
                                cal_nll_sd=cn_d.get("std") if isinstance(cn_d, dict) else None,
                                beta_diff=bd.get("mean") if sp == "val_short_haystack" else None,
                                beta_diff_sd=bd.get("std") if sp == "val_short_haystack" else None,
                                p_value_wilcoxon=wx_sp.get("p_wilcoxon_2sided"),
                            )
                        )
                    comp_acc = am.get("composite_acc", {})
                    comp_cn = am.get("composite_cal_nll", {})
                    if isinstance(comp_acc, dict) and "mean" in comp_acc:
                        rows.append(
                            make_summary_row(
                                stage=stg,
                                campaign_version=cver,
                                benchmark=f"{bmk_base}_{pool_id}_{tier}",
                                split="composite",
                                model_variant=arm,
                                gate_status=verdict,
                                source_path=rel,
                                n_seeds=n_seeds,
                                active_params=ap,
                                total_params=tp,
                                embedding_params=ep,
                                o1_state_bytes=sb,
                                primary_score=comp_acc.get("mean"),
                                primary_score_sd=comp_acc.get("std"),
                                cal_nll=comp_cn.get("mean") if isinstance(comp_cn, dict) else None,
                                cal_nll_sd=comp_cn.get("std") if isinstance(comp_cn, dict) else None,
                                beta_diff=bd.get("mean") if isinstance(bd, dict) else None,
                                beta_diff_sd=bd.get("std") if isinstance(bd, dict) else None,
                                p_value_wilcoxon=wx_arm.get("p_wilcoxon_2sided"),
                            )
                        )
                elif "test_composite" in am:
                    tc = am.get("test_composite", {})
                    vc = am.get("val_composite", {})
                    rows.append(
                        make_summary_row(
                            stage=stg,
                            campaign_version=cver,
                            benchmark=f"{bmk_base}_{pool_id}_{tier}",
                            split="test_composite",
                            model_variant=arm,
                            gate_status=verdict,
                            source_path=rel,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            o1_state_bytes=sb,
                            primary_score=tc.get("mean"),
                            primary_score_sd=tc.get("std"),
                            secondary_score=vc.get("mean"),
                            secondary_score_sd=vc.get("std"),
                            p_value_wilcoxon=wx_arm.get("p_wilcoxon_2sided"),
                        )
                    )
                    for sl_grp, sub_d in sorted(am.get("test_slices", {}).items()):
                        if not isinstance(sub_d, dict):
                            continue
                        for sub_k, sm in sorted(sub_d.items()):
                            if not isinstance(sm, dict):
                                continue
                            acc_d = sm.get("acc", {})
                            nll_d = sm.get("nll", {})
                            rows.append(
                                make_summary_row(
                                    stage=stg,
                                    campaign_version=cver,
                                    benchmark=f"{bmk_base}_{pool_id}_{tier}",
                                    split=f"{sl_grp}_{sub_k}",
                                    model_variant=arm,
                                    gate_status=verdict,
                                    source_path=rel,
                                    n_seeds=n_seeds,
                                    active_params=ap,
                                    total_params=tp,
                                    embedding_params=ep,
                                    o1_state_bytes=sb,
                                    primary_score=acc_d.get("mean"),
                                    primary_score_sd=acc_d.get("std"),
                                    nll_or_loss=nll_d.get("mean"),
                                    nll_or_loss_sd=nll_d.get("std"),
                                )
                            )

    # 16. v1.26..v1.36 Stage-0 diagnostic probes (STAGE0_HARD_STOP; v1.34:0 Stage-0 only, excluding aborted Stage-1 micro_pool_*)
    stage0_specs = [
        ("v1_26_unify", "v1.26:0", "1.26:0", "public/data/v1_26_unify/napkin_probes_1_26.json", "IMM-v126", "IMM-v126-Core"),
        ("v1_27_single_kernel", "v1.27:0", "1.27:0", "public/data/v1_27_single_kernel/napkin_probes_1_27.json", "IMM-v127", "IMM-v127-Core"),
        ("v1_28_serial_kernel", "v1.28:0", "1.28:0", "public/data/v1_28_serial_kernel/napkin_probes_1_28.json", "IMM-v128", "IMM-v128-Core"),
        ("v1_29_marshal_clicker", "v1.29:0", "1.29:0", "public/data/v1_29_marshal_clicker/napkin_probes_1_29.json", "IMM-v129", "IMM-v129-Core"),
        ("v1_30_bar_marshal", "v1.30:0", "1.30:0", "public/data/v1_30_bar_marshal/napkin_probes_1_30.json", "IMM-v130", "IMM-v130-Core"),
        ("v1_31_dualspeed_scaling", "v1.31:0", "1.31:0", "public/data/v1_31_dualspeed_scaling/napkin_probes_1_31.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_32_dualspeed_scaling", "v1.32:0", "1.32:0", "public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_33_around_l1_scaling", "v1.33:0", "1.33:0", "public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_34_fade_scaling", "v1.34:0", "1.34:0", "public/data/v1_34_fade_scaling/napkin_probes_1_34.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_35_linear_key_scaling", "v1.35:0", "1.35:0", "public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_36_dualspeed_2004b_scaling", "v1.36:0", "1.36:0", "public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
    ]
    for stg, cver, vid, rel_np, imm_model, imm_core_model in stage0_specs:
        npd = load_json_rel(rel_np)
        if not isinstance(npd, dict):
            continue
        verdict = verdict_map.get(vid, "FAIL")
        p3 = npd.get("probe3_parity_o1_and_32k", {})
        iso = p3.get("iso_params", {})
        o1b = p3.get("o1_bytes", {})
        ap_core, tp_core, ep_core = extract_params((iso.get("Core_88k") or {}).get(imm_core_model))
        ap_s250, tp_s250, ep_s250 = extract_params((iso.get("S_250k") or {}).get(imm_model))
        sb_core = o1b.get("Core_88k") if isinstance(o1b, dict) else None
        sb_s250 = o1b.get("S_250k") if isinstance(o1b, dict) else None

        p4 = npd.get("probe4_unified_toys", {})
        p4a = p4.get("probe4a_sparse_two_entity", {})
        if isinstance(p4a, dict) and "best_val_acc" in p4a:
            bd4a = p4a.get("beta_sep") if "beta_sep" in p4a else p4a.get("a_sep", p4a.get("a_sep_L1"))
            rows.append(
                make_summary_row(
                    stage=stg,
                    campaign_version=cver,
                    benchmark="toy_sparse_2ent_50noise",
                    split="val",
                    model_variant=imm_model,
                    gate_status=verdict,
                    source_path=rel_np,
                    n_seeds=1,
                    active_params=ap_s250,
                    total_params=tp_s250,
                    embedding_params=ep_s250,
                    o1_state_bytes=sb_s250,
                    primary_score=p4a.get("best_val_acc"),
                    nll_or_loss=p4a.get("last_train_loss"),
                    beta_diff=bd4a,
                )
            )
        p4b = p4.get("probe4b_dense_nonabelian", {})
        if isinstance(p4b, dict):
            s250_4b = p4b.get("s_250k") if isinstance(p4b.get("s_250k"), dict) else p4b
            if isinstance(s250_4b, dict) and "best_val_acc" in s250_4b:
                rows.append(
                    make_summary_row(
                        stage=stg,
                        campaign_version=cver,
                        benchmark="toy_dense_s3_8hop",
                        split="S_250k_val",
                        model_variant=imm_model,
                        gate_status=verdict,
                        source_path=rel_np,
                        n_seeds=1,
                        active_params=ap_s250,
                        total_params=tp_s250,
                        embedding_params=ep_s250,
                        o1_state_bytes=sb_s250,
                        primary_score=s250_4b.get("best_val_acc"),
                        nll_or_loss=s250_4b.get("last_train_loss"),
                    )
                )
            core_4b = p4b.get("core_88k", {})
            if isinstance(core_4b, dict) and "best_val_acc" in core_4b:
                rows.append(
                    make_summary_row(
                        stage=stg,
                        campaign_version=cver,
                        benchmark="toy_dense_s3_8hop",
                        split="Core_88k_val",
                        model_variant=imm_core_model,
                        gate_status=verdict,
                        source_path=rel_np,
                        n_seeds=1,
                        active_params=ap_core,
                        total_params=tp_core,
                        embedding_params=ep_core,
                        o1_state_bytes=sb_core,
                        primary_score=core_4b.get("best_val_acc"),
                    )
                )

        p5 = npd.get("probe5_val_only_benchmark", {})
        p5_seed = p5.get("seed")

        def _append_p5_core_summary(c_sub: dict[str, Any], mvar_c: str) -> None:
            ap_c, tp_c, ep_c = extract_params((iso.get("Core_88k") or {}).get(mvar_c))
            tlog = c_sub.get("train_log", {})
            rows.append(
                make_summary_row(
                    stage=stg,
                    campaign_version=cver,
                    benchmark="core_4slice_stage0_val",
                    split="val_composite",
                    model_variant=mvar_c,
                    gate_status=verdict,
                    source_path=rel_np,
                    n_seeds=1 if p5_seed is not None else None,
                    active_params=ap_c,
                    total_params=tp_c,
                    embedding_params=ep_c,
                    o1_state_bytes=sb_core,
                    primary_score=c_sub.get("val_composite"),
                    nll_or_loss=tlog.get("loss_last") if isinstance(tlog, dict) else None,
                )
            )
            for sl_grp, sub_d in sorted((c_sub.get("val_slices") or {}).items()):
                if not isinstance(sub_d, dict):
                    continue
                for sub_k, sm in sorted(sub_d.items()):
                    if not isinstance(sm, dict) or "acc" not in sm:
                        continue
                    rows.append(
                        make_summary_row(
                            stage=stg,
                            campaign_version=cver,
                            benchmark="core_4slice_stage0_val",
                            split=f"{sl_grp}_{sub_k}",
                            model_variant=mvar_c,
                            gate_status=verdict,
                            source_path=rel_np,
                            n_seeds=1 if p5_seed is not None else None,
                            active_params=ap_c,
                            total_params=tp_c,
                            embedding_params=ep_c,
                            o1_state_bytes=sb_core,
                            primary_score=sm.get("acc"),
                            nll_or_loss=sm.get("nll"),
                        )
                    )

        core5 = p5.get("core_88k", {})
        if isinstance(core5, dict):
            if "dualspeed" in core5 or "standard" in core5:
                for sub_arm_k, default_mvar in [("dualspeed", imm_core_model), ("standard", "IMM-Standard-Core")]:
                    sub_c = core5.get(sub_arm_k)
                    if isinstance(sub_c, dict) and "val_composite" in sub_c:
                        _append_p5_core_summary(sub_c, sub_c.get("arm", default_mvar))
            elif "val_composite" in core5:
                _append_p5_core_summary(core5, imm_core_model)

        def _append_p5_bb_summary(b_sub: dict[str, Any], mvar_b: str) -> None:
            ap_b, tp_b, ep_b = extract_params((iso.get("S_250k") or {}).get(mvar_b))
            tmeta = b_sub.get("train_meta", {})
            bd_val = b_sub.get("beta_diff_fact_minus_dist", b_sub.get("a_diff_fact_minus_dist"))
            rows.append(
                make_summary_row(
                    stage=stg,
                    campaign_version=cver,
                    benchmark="babilong_stage0_val",
                    split="val_short_haystack",
                    model_variant=mvar_b,
                    gate_status=verdict,
                    source_path=rel_np,
                    n_seeds=1 if p5_seed is not None else None,
                    active_params=ap_b,
                    total_params=tp_b,
                    embedding_params=ep_b,
                    o1_state_bytes=sb_s250,
                    primary_score=b_sub.get("val_short_acc"),
                    beta_diff=bd_val,
                )
            )
            if isinstance(tmeta, dict) and "val_0k_acc" in tmeta:
                rows.append(
                    make_summary_row(
                        stage=stg,
                        campaign_version=cver,
                        benchmark="babilong_stage0_val",
                        split="val_0k",
                        model_variant=mvar_b,
                        gate_status=verdict,
                        source_path=rel_np,
                        n_seeds=1 if p5_seed is not None else None,
                        active_params=ap_b,
                        total_params=tp_b,
                        embedding_params=ep_b,
                        o1_state_bytes=sb_s250,
                        primary_score=tmeta.get("val_0k_acc"),
                    )
                )
            if isinstance(tmeta, dict) and "best_val_comp" in tmeta:
                rows.append(
                    make_summary_row(
                        stage=stg,
                        campaign_version=cver,
                        benchmark="babilong_stage0_val",
                        split="val_composite",
                        model_variant=mvar_b,
                        gate_status=verdict,
                        source_path=rel_np,
                        n_seeds=1 if p5_seed is not None else None,
                        active_params=ap_b,
                        total_params=tp_b,
                        embedding_params=ep_b,
                        o1_state_bytes=sb_s250,
                        primary_score=tmeta.get("best_val_comp"),
                    )
                )

        bb5 = p5.get("s_250k_babilong", {})
        if isinstance(bb5, dict):
            if "dualspeed" in bb5 or "standard" in bb5:
                for sub_arm_k, default_mvar in [("dualspeed", imm_model), ("standard", "IMM-Standard")]:
                    sub_b = bb5.get(sub_arm_k)
                    if isinstance(sub_b, dict) and "val_short_acc" in sub_b:
                        _append_p5_bb_summary(sub_b, sub_b.get("arm", default_mvar))
            elif "val_short_acc" in bb5:
                _append_p5_bb_summary(bb5, imm_model)

    rows.sort(
        key=lambda r: (
            r["campaign_version"],
            r["stage"],
            r["benchmark"],
            r["split"],
            r["model_variant"],
            r["source_path"],
        )
    )
    return rows


def make_seed_row(
    *,
    seed: int,
    is_repeat: bool,
    stage: str,
    campaign_version: str,
    benchmark: str,
    split: str,
    model_variant: str,
    source_path: str,
    block_size: Any = None,
    active_params: str = "NA",
    o1_state_bytes: Any = None,
    accuracy: Any = None,
    nll_or_loss: Any = None,
    cal_nll: Any = None,
    ece_15: Any = None,
    beta_fact: Any = None,
    beta_distractor: Any = None,
    beta_diff: Any = None,
    latency_ms: Any = None,
    memory_mb: Any = None,
) -> dict[str, str]:
    arch, is_imm = classify_model(model_variant)
    return {
        "seed": str(int(seed)),
        "is_repeat": fmt_bool(is_repeat),
        "stage": fmt_str(stage),
        "campaign_version": fmt_str(campaign_version),
        "benchmark": fmt_str(benchmark),
        "split": fmt_str(split),
        "model_variant": fmt_str(model_variant),
        "architecture_family": arch,
        "is_imm": fmt_bool(is_imm),
        "block_size": fmt_int(block_size),
        "active_params": active_params,
        "o1_state_bytes": fmt_int(o1_state_bytes),
        "accuracy": fmt_num(accuracy),
        "nll_or_loss": fmt_num(nll_or_loss),
        "cal_nll": fmt_num(cal_nll),
        "ece_15": fmt_num(ece_15),
        "beta_fact": fmt_num(beta_fact),
        "beta_distractor": fmt_num(beta_distractor),
        "beta_diff": fmt_num(beta_diff),
        "latency_ms": fmt_num(latency_ms),
        "memory_mb": fmt_num(memory_mb),
        "source_path": source_path,
    }


def collect_seed_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    def add_seed_dir(rel_dir: str, handler) -> None:
        for rel in list_rel_files(rel_dir, "seed_*.json"):
            d = load_json_rel(rel)
            if isinstance(d, dict):
                handler(rel, d)

    # stage4a_rls
    def h_stage4a(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = (d.get("peak_vram_bytes") or 0) / (1024 * 1024) if d.get("peak_vram_bytes") else None
        for arm, am in sorted(d.get("arms", {}).items()):
            ap, _, _ = extract_params(am.get("params"))
            for mode, mmap in sorted(am.get("modes", {}).items()):
                for sp, sub_d in sorted(mmap.items()):
                    if not isinstance(sub_d, dict):
                        continue
                    for sub_k, sm in sorted(sub_d.items()):
                        if not isinstance(sm, dict) or "acc" not in sm:
                            continue
                        rows.append(
                            make_seed_row(
                                seed=seed,
                                is_repeat=rep,
                                stage="stage4a_rls",
                                campaign_version="v1.04",
                                benchmark="latent_physics_rls",
                                split=f"{mode}.{sp}.{sub_k}",
                                model_variant=arm,
                                source_path=rel,
                                active_params=ap,
                                accuracy=sm.get("acc"),
                                nll_or_loss=sm.get("nll"),
                                cal_nll=sm.get("cal_nll"),
                                ece_15=sm.get("ece"),
                                memory_mb=vram,
                            )
                        )

    # stage4d_sequential_rivals
    def h_stage4d(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = (d.get("peak_vram_bytes") or 0) / (1024 * 1024) if d.get("peak_vram_bytes") else None
        for arm, am in sorted(d.get("arms", {}).items()):
            ap, _, _ = extract_params(am.get("params"))
            for mode, mmap in sorted(am.get("modes", {}).items()):
                for sp, sub_d in sorted(mmap.items()):
                    if not isinstance(sub_d, dict):
                        continue
                    for sub_k, sm in sorted(sub_d.items()):
                        if not isinstance(sm, dict) or "acc" not in sm:
                            continue
                        rows.append(
                            make_seed_row(
                                seed=seed,
                                is_repeat=rep,
                                stage="stage4d_sequential_rivals",
                                campaign_version="v1.04",
                                benchmark="sequential_rivals",
                                split=f"{mode}.{sp}.{sub_k}",
                                model_variant=arm,
                                source_path=rel,
                                active_params=ap,
                                accuracy=sm.get("acc"),
                                nll_or_loss=sm.get("nll"),
                                cal_nll=sm.get("cal_nll"),
                                ece_15=sm.get("ece"),
                                memory_mb=vram,
                            )
                        )

    # stage8b_drift_haystack
    def h_stage8b(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = (d.get("peak_vram_bytes") or 0) / (1024 * 1024) if d.get("peak_vram_bytes") else None
        p8b = d.get("params", {})
        for sp_top, amap in sorted(d.get("protocol1", {}).items()):
            if not isinstance(amap, dict):
                continue
            for arm, smap in sorted(amap.items()):
                if not isinstance(smap, dict) or arm == "surprise_diagnostics":
                    continue
                ap, _, _ = extract_params(p8b.get(arm))
                for sl, sm in sorted(smap.items()):
                    if not isinstance(sm, dict) or "acc" not in sm:
                        continue
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage="stage8b_drift_haystack",
                            campaign_version="v1.08",
                            benchmark="drift_haystack_p1",
                            split=f"{sp_top}.{sl}",
                            model_variant=arm,
                            source_path=rel,
                            active_params=ap,
                            accuracy=sm.get("acc"),
                            nll_or_loss=sm.get("nll"),
                            memory_mb=vram,
                        )
                    )

    # stage10a_wall1_comp_recon
    def h_stage10a(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = d.get("peak_vram_mib")
        for proto in ("protocol_a", "protocol_b"):
            pd = d.get(proto, {})
            pmap = pd.get("params", {})
            for arm, sp_map in sorted(pd.get("results", {}).items()):
                ap, _, _ = extract_params(pmap.get(arm))
                for sp, sm in sorted(sp_map.items()):
                    if not isinstance(sm, dict):
                        continue
                    acc = sm.get("acc", sm.get("p2_all_acc"))
                    if acc is None:
                        continue
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage="stage10a_wall1_comp_recon",
                            campaign_version="v1.10:1",
                            benchmark=f"wall1_{proto}",
                            split=sp,
                            model_variant=arm,
                            source_path=rel,
                            active_params=ap,
                            accuracy=acc,
                            nll_or_loss=sm.get("nll"),
                            cal_nll=sm.get("cal_nll"),
                            memory_mb=vram,
                        )
                    )

    # stage10b_wall2_qwen_text
    def h_stage10b(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        for arm, am in sorted(d.get("task_b1_propara", {}).items()):
            ap, _, _ = extract_params(am.get("params"))
            for sp, sm in sorted(am.get("slices", {}).items()):
                rows.append(
                    make_seed_row(
                        seed=seed,
                        is_repeat=rep,
                        stage="stage10b_wall2_qwen_text",
                        campaign_version="v1.10:2",
                        benchmark="wall2_propara_b1",
                        split=sp,
                        model_variant=arm,
                        source_path=rel,
                        active_params=ap,
                        accuracy=sm.get("acc"),
                        nll_or_loss=sm.get("nll"),
                    )
                )
        for arm, am in sorted(d.get("task_b2_longmemeval", {}).items()):
            ap, _, _ = extract_params(am.get("params"))
            rows.append(
                make_seed_row(
                    seed=seed,
                    is_repeat=rep,
                    stage="stage10b_wall2_qwen_text",
                    campaign_version="v1.10:2",
                    benchmark="wall2_longmemeval_b2",
                    split="overall",
                    model_variant=arm,
                    source_path=rel,
                    active_params=ap,
                    accuracy=am.get("substring_recall"),
                )
            )

    # v1_11_1_stress
    def h_v111(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = d.get("peak_vram_mib")
        pmap = d.get("params", {})
        for arm, am in sorted(d.get("results", {}).items()):
            ap, _, _ = extract_params(pmap.get(arm))
            for sgrp, smap in sorted(am.get("slices", {}).items()):
                if not isinstance(smap, dict):
                    continue
                for sl, sm in sorted(smap.items()):
                    if isinstance(sm, dict) and "acc" in sm:
                        rows.append(
                            make_seed_row(
                                seed=seed,
                                is_repeat=rep,
                                stage="v1_11_1_stress",
                                campaign_version="v1.11:1",
                                benchmark="core_stress",
                                split=f"{sgrp}_{sl}",
                                model_variant=arm,
                                source_path=rel,
                                active_params=ap,
                                accuracy=sm.get("acc"),
                                nll_or_loss=sm.get("nll"),
                                memory_mb=vram,
                            )
                        )

    # v1_11_2_prose_invention & v1_12_4_prose_verify
    def h_prose(stg: str, cver: str) -> Any:
        def _fn(rel: str, d: dict[str, Any]) -> None:
            seed = int(d["seed"])
            rep = bool(d.get("repeat", False))
            for arm, am in sorted(d.get("tasks_p1_p2", {}).items()):
                ap, _, _ = extract_params(am.get("params"))
                sb = am.get("o1_state_bytes_per_entity")
                vram = (am.get("peak_vram_bytes") or 0) / (1024 * 1024) if am.get("peak_vram_bytes") else None
                lat = am.get("query_latency_ms")
                for sp in ("p1", "p2"):
                    if sp in am and isinstance(am[sp], dict):
                        rows.append(
                            make_seed_row(
                                seed=seed,
                                is_repeat=rep,
                                stage=stg,
                                campaign_version=cver,
                                benchmark=f"prose_{sp}",
                                split="test",
                                model_variant=arm,
                                source_path=rel,
                                active_params=ap,
                                o1_state_bytes=sb,
                                accuracy=am[sp].get("text_acc"),
                                nll_or_loss=am[sp].get("nll"),
                                latency_ms=lat if sp == "p1" else None,
                                memory_mb=vram if sp == "p1" else None,
                            )
                        )
            p3 = d.get("task_p3_propara", {})
            if isinstance(p3, dict) and "overall_acc" in p3:
                ap, _, _ = extract_params(p3.get("params"))
                for sp, ak, nk in [("overall", "overall_acc", "overall_nll"), ("held", "held_acc", "held_nll")]:
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage=stg,
                            campaign_version=cver,
                            benchmark="propara_p3",
                            split=sp,
                            model_variant=f"{cver}-ProPara",
                            source_path=rel,
                            active_params=ap,
                            accuracy=p3.get(ak),
                            nll_or_loss=p3.get(nk),
                        )
                    )
        return _fn

    # v1_12_tournament
    def h_v112(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = d.get("peak_vram_mib")
        pmap = d.get("params", {})
        sba = d.get("state_bytes_audit", {})
        ap0, _, _ = extract_params(pmap.get("T0"))
        for kname, km in sorted(d.get("stage_1_12_1", {}).items()):
            rows.append(
                make_seed_row(
                    seed=seed,
                    is_repeat=rep,
                    stage="v1_12_tournament",
                    campaign_version="v1.12:1",
                    benchmark="core_knockout",
                    split="test_composite",
                    model_variant=kname,
                    source_path=rel,
                    active_params=ap0,
                    accuracy=km.get("test_composite"),
                    memory_mb=vram,
                )
            )
        for tname, kmap in sorted(d.get("stage_1_12_2", {}).items()):
            ap, _, _ = extract_params(pmap.get(tname))
            sb = (sba.get(tname) or {}).get("state_bytes_T48")
            for kname, km in sorted(kmap.items()):
                rows.append(
                    make_seed_row(
                        seed=seed,
                        is_repeat=rep,
                        stage="v1_12_tournament",
                        campaign_version="v1.12:2",
                        benchmark="core_trunk_perm",
                        split="test_composite",
                        model_variant=f"{tname}+{kname}",
                        source_path=rel,
                        active_params=ap,
                        o1_state_bytes=sb,
                        accuracy=km.get("test_composite"),
                        memory_mb=vram,
                    )
                )

    # v1_13_core_refinement
    def h_v113_core(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = d.get("peak_vram_mib")
        pmap = d.get("params", {})
        sba = d.get("state_bytes_audit", {})
        ap4, _, _ = extract_params(pmap.get("T4"))
        for mname, mm in sorted(d.get("stage_1_13_1", {}).items()):
            sb = (sba.get(f"T4+{mname}") or {}).get("state_bytes_T48")
            rows.append(
                make_seed_row(
                    seed=seed,
                    is_repeat=rep,
                    stage="v1_13_core_refinement",
                    campaign_version="v1.13:1",
                    benchmark="core_filter_refinement",
                    split="test_composite",
                    model_variant=f"T4+{mname}",
                    source_path=rel,
                    active_params=ap4,
                    o1_state_bytes=sb,
                    accuracy=mm.get("test_composite"),
                    memory_mb=vram,
                )
            )
        for tname, mmap in sorted(d.get("stage_1_13_2", {}).items()):
            ap, _, _ = extract_params(pmap.get(tname))
            for mkey, mm in sorted(mmap.items()):
                rows.append(
                    make_seed_row(
                        seed=seed,
                        is_repeat=rep,
                        stage="v1_13_core_refinement",
                        campaign_version="v1.13:2",
                        benchmark="core_monoid_trunks",
                        split="test_composite",
                        model_variant=f"{tname}+{mkey}",
                        source_path=rel,
                        active_params=ap,
                        accuracy=mm.get("test_composite"),
                        memory_mb=vram,
                    )
                )

    # v1_13_wu_sidecar
    def h_v113_wu(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        for arm, am in sorted(d.get("arms", {}).items()):
            ap, _, _ = extract_params(am.get("params"))
            lat = am.get("query_latency_ms")
            for sp, mk in [("p1", "text_acc"), ("p2", "text_acc"), ("p4", "consequence_acc")]:
                if sp in am and isinstance(am[sp], dict):
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage="v1_13_wu_sidecar",
                            campaign_version="v1.13:4",
                            benchmark=f"prose_sidecar_{sp}",
                            split="test",
                            model_variant=arm,
                            source_path=rel,
                            active_params=ap,
                            accuracy=am[sp].get(mk),
                            latency_ms=lat if sp == "p1" else None,
                        )
                    )

    # v1_14_native (core + s5)
    def h_v114(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        if "stage_1_14_2" in d:
            vram = d.get("peak_vram_mib")
            pmap = d.get("params", {})
            sba = d.get("state_bytes_audit", {})
            ap0, _, _ = extract_params(pmap.get("U0"))
            for fname, fm in sorted(d.get("stage_1_14_2", {}).items()):
                sb = (sba.get(f"U0+{fname}") or {}).get("T48")
                rows.append(
                    make_seed_row(
                        seed=seed,
                        is_repeat=rep,
                        stage="v1_14_native",
                        campaign_version="v1.14:2",
                        benchmark="core_cabinet_filters",
                        split="test_composite",
                        model_variant=f"U0+{fname}",
                        source_path=rel,
                        active_params=ap0,
                        o1_state_bytes=sb,
                        accuracy=fm.get("test_composite"),
                        memory_mb=vram,
                    )
                )
            for uname, fmap in sorted(d.get("stage_1_14_3", {}).items()):
                ap, _, _ = extract_params(pmap.get(uname))
                for fkey, fm in sorted(fmap.items()):
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage="v1_14_native",
                            campaign_version="v1.14:3",
                            benchmark="core_native_trunks",
                            split="test_composite",
                            model_variant=f"{uname}+{fkey}",
                            source_path=rel,
                            active_params=ap,
                            accuracy=fm.get("test_composite"),
                            memory_mb=vram,
                        )
                    )
        elif "test" in d and "budgets" in d:
            for arm, bmap in sorted(d.get("test", {}).items()):
                if not isinstance(bmap, dict):
                    continue
                for bud, smap in sorted(bmap.items()):
                    if not isinstance(smap, dict):
                        continue
                    for sl, am in sorted(smap.items()):
                        if isinstance(am, dict) and "acc" in am:
                            rows.append(
                                make_seed_row(
                                    seed=seed,
                                    is_repeat=rep,
                                    stage="v1_14_native_s5",
                                    campaign_version="v1.14:4",
                                    benchmark="s5_active_query",
                                    split=f"budget_{bud}.{sl}",
                                    model_variant=arm,
                                    source_path=rel,
                                    accuracy=am.get("acc"),
                                    nll_or_loss=am.get("nll"),
                                    ece_15=am.get("ece"),
                                )
                            )

    # v1_15_diagnostics
    def h_v115(rel: str, d: dict[str, Any]) -> None:
        seed = int(d["seed"])
        rep = bool(d.get("repeat", False))
        vram = d.get("peak_vram_mib")
        pmap = d.get("params", {})
        for entry in d.get("stage_1_15_1", {}).get("scoreboard", []):
            sl = entry.get("slice", "NA")
            for arm in ("CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7", "U1+F0", "0p_Majority", "0p_ActionMarginal", "Bayes_8Drawer"):
                if arm in entry:
                    norm_arm = arm.replace("0p_", "0p-")
                    ap, _, _ = extract_params(pmap.get(norm_arm.split("+")[0]))
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage="v1_15_diagnostics",
                            campaign_version="v1.15:1",
                            benchmark="bayes_ceiling_scoreboard",
                            split=sl,
                            model_variant=norm_arm,
                            source_path=rel,
                            active_params=ap,
                            accuracy=entry.get(arm),
                            memory_mb=vram,
                        )
                    )
        for tlen, tmap in sorted(d.get("stage_1_15_2", {}).get("audit_2A_stream_length", {}).items()):
            if not isinstance(tmap, dict):
                continue
            for arm, am in sorted(tmap.items()):
                if isinstance(am, dict) and "acc" in am:
                    rows.append(
                        make_seed_row(
                            seed=seed,
                            is_repeat=rep,
                            stage="v1_15_diagnostics",
                            campaign_version="v1.15:2",
                            benchmark="long_horizon_2A",
                            split=f"T_{tlen}",
                            model_variant=arm,
                            source_path=rel,
                            accuracy=am.get("acc"),
                            nll_or_loss=am.get("nll"),
                            memory_mb=vram,
                        )
                    )

    # v1_16_core, v1_17_core, v1_18_core
    def h_core_16_18(stg: str, cver: str, sec_key: str) -> Any:
        def _fn(rel: str, d: dict[str, Any]) -> None:
            if sec_key not in d:
                return
            seed = int(d["seed"])
            rep = bool(d.get("repeat", False))
            vram = d.get("peak_vram_mib")
            o1a = d.get("o1_byte_audits", {})
            for arm, am in sorted(d.get(sec_key, {}).items()):
                ap, _, _ = extract_params(am.get("params"))
                sb_sizes = (o1a.get(arm) or {}).get("sizes", {})
                sb = next(iter(sb_sizes.values()), None) if isinstance(sb_sizes, dict) else None
                rows.append(
                    make_seed_row(
                        seed=seed,
                        is_repeat=rep,
                        stage=stg,
                        campaign_version=cver,
                        benchmark="core_4slice",
                        split="test_composite",
                        model_variant=arm,
                        source_path=rel,
                        active_params=ap,
                        o1_state_bytes=sb,
                        accuracy=am.get("test_composite"),
                        memory_mb=vram,
                    )
                )
        return _fn

    # v1_19_ext & v1_20_bwd
    def h_ext_19_20(stg: str, cver: str) -> Any:
        def _fn(rel: str, d: dict[str, Any]) -> None:
            seed = int(d["seed"])
            rep = bool(d.get("repeat", False))
            phase = d.get("phase", "train" if "train" in rel else "eval")
            bdiag = d.get("beta_diagnostic_val_short_haystack") or {}
            res = d.get("results", {})
            if phase == "train":
                for arm, am in sorted(res.items()):
                    if not isinstance(am, dict):
                        continue
                    ap, _, _ = extract_params(am.get("param_counts"))
                    sb = am.get("o1_state_bytes")
                    for split_top in ("val", "test"):
                        sdict = am.get(split_top, {})
                        for bmk_k, bm in sorted(sdict.items()):
                            if not isinstance(bm, dict) or "acc" not in bm:
                                continue
                            rows.append(
                                make_seed_row(
                                    seed=seed,
                                    is_repeat=rep,
                                    stage=f"{stg}_train",
                                    campaign_version=cver,
                                    benchmark=bmk_k,
                                    split=split_top,
                                    model_variant=arm,
                                    source_path=rel,
                                    active_params=ap,
                                    o1_state_bytes=sb,
                                    accuracy=bm.get("acc"),
                                    nll_or_loss=bm.get("nll"),
                                    cal_nll=bm.get("cal_nll"),
                                    ece_15=bm.get("ece_15"),
                                    memory_mb=d.get("peak_vram_mib"),
                                )
                            )
            else:
                for arm, am in sorted(res.items()):
                    if not isinstance(am, dict):
                        continue
                    for bmk in ("statebench", "babilong"):
                        for sp, sm in sorted(am.get(bmk, {}).items()):
                            if not isinstance(sm, dict) or "acc" not in sm:
                                continue
                            is_imm_b = arm in ("IMM-BilinearZeroScaffold", "IMM-ZeroScaffold") and bmk == "statebench" and sp == "test_1x"
                            rows.append(
                                make_seed_row(
                                    seed=seed,
                                    is_repeat=rep,
                                    stage=f"{stg}_eval",
                                    campaign_version=cver,
                                    benchmark=bmk,
                                    split=sp,
                                    model_variant=arm,
                                    source_path=rel,
                                    o1_state_bytes=sm.get("o1_state_bytes"),
                                    accuracy=sm.get("acc"),
                                    nll_or_loss=sm.get("nll"),
                                    cal_nll=sm.get("cal_nll"),
                                    ece_15=sm.get("ece_15"),
                                    beta_fact=bdiag.get("mean_beta_fact") if is_imm_b else None,
                                    beta_distractor=bdiag.get("mean_beta_distractor") if is_imm_b else None,
                                    beta_diff=bdiag.get("beta_diff_fact_minus_dist") if is_imm_b else None,
                                    latency_ms=sm.get("ms_per_query"),
                                    memory_mb=sm.get("peak_vram_mib"),
                                )
                            )
        return _fn

    add_seed_dir("public/data/stage4a_rls", h_stage4a)
    add_seed_dir("public/data/stage4d_sequential_rivals", h_stage4d)
    add_seed_dir("public/data/stage8b_drift_haystack", h_stage8b)
    add_seed_dir("public/data/stage10a_wall1_comp_recon", h_stage10a)
    add_seed_dir("public/data/stage10b_wall2_qwen_text", h_stage10b)
    add_seed_dir("public/data/v1_11_1_stress", h_v111)
    add_seed_dir("public/data/v1_11_2_prose_invention", h_prose("v1_11_2_prose_invention", "v1.11:2"))
    add_seed_dir("public/data/v1_12_4_prose_verify", h_prose("v1_12_4_prose_verify", "v1.12:4"))
    add_seed_dir("public/data/v1_12_tournament", h_v112)
    add_seed_dir("public/data/v1_13_core_refinement", h_v113_core)
    add_seed_dir("public/data/v1_13_wu_sidecar", h_v113_wu)
    add_seed_dir("public/data/v1_14_native", h_v114)
    add_seed_dir("public/data/v1_15_diagnostics", h_v115)
    add_seed_dir("public/data/v1_16_core", h_core_16_18("v1_16_core", "v1.16:1", "stage_1_16_1"))
    add_seed_dir("public/data/v1_17_core", h_core_16_18("v1_17_core", "v1.17:1", "stage_1_17_1"))
    add_seed_dir("public/data/v1_18_core", h_core_16_18("v1_18_core", "v1.18:1", "stage_1_18_1"))
    add_seed_dir("public/data/v1_19_ext", h_ext_19_20("v1_19_ext", "v1.19"))
    add_seed_dir("public/data/v1_20_bwd", h_ext_19_20("v1_20_bwd", "v1.20"))

    # Also harvest per-seed records inside repaired_r1..r6b!
    repaired_seed_specs = [
        ("repaired_r1", "v1.02_repaired", "nonmultiset_world", "public/data/repaired_r1_nonmultiset.json"),
        ("repaired_r2", "v1.03_repaired", "propara", "public/data/repaired_r2_propara.json"),
        ("repaired_r3", "v1.04_repaired", "latent_physics", "public/data/repaired_r3_latent_physics.json"),
        ("repaired_r4", "v1.05_repaired", "fb15k237", "public/data/repaired_r4_fb15k237.json"),
        ("repaired_r5", "v1.07_repaired", "json_schema", "public/data/repaired_r5_json_schema.json"),
        ("repaired_r6a", "v1.08_repaired", "mq_niah", "public/data/repaired_r6a_mq_niah.json"),
        ("repaired_r6b", "v1.08_repaired", "drift_haystack", "public/data/repaired_r6b_drift_haystack.json"),
    ]
    for stg, cver, bmk, rel in repaired_seed_specs:
        d = load_json_rel(rel)
        if not isinstance(d, dict):
            continue
        judge = d.get("judge", {})
        seeds_list = d.get("pooled_seeds", [])
        sample_arms = (d.get("pooled_records") or [{}])[0].get("arms", {})
        grouped_ps: dict[tuple[str, str], dict[str, list[Any]]] = defaultdict(dict)
        for key, val in judge.get("pooled", {}).items():
            if not isinstance(val, dict) or "per_seed" not in val:
                continue
            parts = key.split(".")
            if parts[0] == "arms" and len(parts) >= 4:
                arm, metric, sp = parts[1], parts[-1], ".".join(parts[2:-1])
            elif len(parts) >= 3:
                arm, metric, sp = parts[1], parts[-1], f"{parts[0]}.{'.'.join(parts[2:-1])}"
            else:
                continue
            grouped_ps[(arm, sp)][metric] = val["per_seed"]
        for (arm, sp), mlists in sorted(grouped_ps.items()):
            p_info = sample_arms.get(arm, {}).get("params") if isinstance(sample_arms.get(arm), dict) else None
            ap, _, _ = extract_params(p_info)
            acc_l = mlists.get("acc") or mlists.get("hard_next") or mlists.get("filt_top1") or mlists.get("s2_state_acc") or mlists.get("e2e_true_json_exact")
            nll_l = mlists.get("nll") or mlists.get("raw_nll")
            cnll_l = mlists.get("cal_nll")
            lat_l = mlists.get("eval_ms")
            if acc_l is None and cnll_l is None and nll_l is None:
                continue
            for idx, seed_val in enumerate(seeds_list):
                rows.append(
                    make_seed_row(
                        seed=int(seed_val),
                        is_repeat=False,
                        stage=stg,
                        campaign_version=cver,
                        benchmark=bmk,
                        split=sp,
                        model_variant=arm,
                        source_path=rel,
                        active_params=ap,
                        accuracy=acc_l[idx] if acc_l and idx < len(acc_l) else None,
                        nll_or_loss=nll_l[idx] if nll_l and idx < len(nll_l) else None,
                        cal_nll=cnll_l[idx] if cnll_l and idx < len(cnll_l) else None,
                        latency_ms=lat_l[idx] if lat_l and idx < len(lat_l) else None,
                    )
                )

    # Also harvest seed=209 Stage-0 VAL-ONLY runs for v1.26..v1.36 (v1.34:0 Stage-0 only, excluding aborted Stage-1 micro_pool_*)!
    for stg, cver, rel_np, imm_model, imm_core_model in [
        ("v1_26_unify", "v1.26:0", "public/data/v1_26_unify/napkin_probes_1_26.json", "IMM-v126", "IMM-v126-Core"),
        ("v1_27_single_kernel", "v1.27:0", "public/data/v1_27_single_kernel/napkin_probes_1_27.json", "IMM-v127", "IMM-v127-Core"),
        ("v1_28_serial_kernel", "v1.28:0", "public/data/v1_28_serial_kernel/napkin_probes_1_28.json", "IMM-v128", "IMM-v128-Core"),
        ("v1_29_marshal_clicker", "v1.29:0", "public/data/v1_29_marshal_clicker/napkin_probes_1_29.json", "IMM-v129", "IMM-v129-Core"),
        ("v1_30_bar_marshal", "v1.30:0", "public/data/v1_30_bar_marshal/napkin_probes_1_30.json", "IMM-v130", "IMM-v130-Core"),
        ("v1_31_dualspeed_scaling", "v1.31:0", "public/data/v1_31_dualspeed_scaling/napkin_probes_1_31.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_32_dualspeed_scaling", "v1.32:0", "public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_33_around_l1_scaling", "v1.33:0", "public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_34_fade_scaling", "v1.34:0", "public/data/v1_34_fade_scaling/napkin_probes_1_34.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_35_linear_key_scaling", "v1.35:0", "public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1_36_dualspeed_2004b_scaling", "v1.36:0", "public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
    ]:
        npd = load_json_rel(rel_np)
        if not isinstance(npd, dict):
            continue
        p3 = npd.get("probe3_parity_o1_and_32k", {})
        iso = p3.get("iso_params", {})
        o1b = p3.get("o1_bytes", {})
        sb_core = o1b.get("Core_88k") if isinstance(o1b, dict) else None
        sb_s250 = o1b.get("S_250k") if isinstance(o1b, dict) else None
        p5 = npd.get("probe5_val_only_benchmark", {})
        seed_val = int(p5.get("seed", 209))
        core_bs = 1 if cver in ("v1.31:0", "v1.32:0", "v1.33:0", "v1.34:0", "v1.35:0", "v1.36:0") else 16

        def _append_p5_core_seed(c_sub: dict[str, Any], mvar_c: str) -> None:
            ap_c, _, _ = extract_params((iso.get("Core_88k") or {}).get(mvar_c))
            tlog = c_sub.get("train_log", {})
            rows.append(
                make_seed_row(
                    seed=seed_val,
                    is_repeat=False,
                    stage=stg,
                    campaign_version=cver,
                    benchmark="core_4slice_stage0_val",
                    split="val_composite",
                    model_variant=mvar_c,
                    source_path=rel_np,
                    block_size=core_bs,
                    active_params=ap_c,
                    o1_state_bytes=sb_core,
                    accuracy=c_sub.get("val_composite"),
                    nll_or_loss=tlog.get("loss_last") if isinstance(tlog, dict) else None,
                )
            )
            for sl_grp, sub_d in sorted((c_sub.get("val_slices") or {}).items()):
                if not isinstance(sub_d, dict):
                    continue
                for sub_k, sm in sorted(sub_d.items()):
                    if not isinstance(sm, dict) or "acc" not in sm:
                        continue
                    rows.append(
                        make_seed_row(
                            seed=seed_val,
                            is_repeat=False,
                            stage=stg,
                            campaign_version=cver,
                            benchmark="core_4slice_stage0_val",
                            split=f"{sl_grp}_{sub_k}",
                            model_variant=mvar_c,
                            source_path=rel_np,
                            block_size=core_bs,
                            active_params=ap_c,
                            o1_state_bytes=sb_core,
                            accuracy=sm.get("acc"),
                            nll_or_loss=sm.get("nll"),
                        )
                    )

        core5 = p5.get("core_88k", {})
        if isinstance(core5, dict):
            if "dualspeed" in core5 or "standard" in core5:
                for sub_arm_k, default_mvar in [("dualspeed", imm_core_model), ("standard", "IMM-Standard-Core")]:
                    sub_c = core5.get(sub_arm_k)
                    if isinstance(sub_c, dict) and "val_composite" in sub_c:
                        _append_p5_core_seed(sub_c, sub_c.get("arm", default_mvar))
            elif "val_composite" in core5:
                _append_p5_core_seed(core5, imm_core_model)

        def _append_p5_bb_seed(b_sub: dict[str, Any], mvar_b: str) -> None:
            ap_b, _, _ = extract_params((iso.get("S_250k") or {}).get(mvar_b))
            tmeta = b_sub.get("train_meta", {})
            bdiag = b_sub.get("beta_diag_val_short_haystack") or b_sub.get("gate_stats") or {}
            b_fact = bdiag.get("mean_beta_fact", bdiag.get("a_fact_mean"))
            b_dist = bdiag.get("mean_beta_distractor", bdiag.get("a_distractor_mean"))
            b_diff = bdiag.get("beta_diff_fact_minus_dist", bdiag.get("a_diff"))
            rows.append(
                make_seed_row(
                    seed=seed_val,
                    is_repeat=False,
                    stage=stg,
                    campaign_version=cver,
                    benchmark="babilong_stage0_val",
                    split="val_short_haystack",
                    model_variant=mvar_b,
                    source_path=rel_np,
                    block_size=tmeta.get("block_size", 16) if isinstance(tmeta, dict) else 16,
                    active_params=ap_b,
                    o1_state_bytes=sb_s250,
                    accuracy=b_sub.get("val_short_acc"),
                    beta_fact=b_fact,
                    beta_distractor=b_dist,
                    beta_diff=b_diff,
                )
            )
            if isinstance(tmeta, dict) and "val_0k_acc" in tmeta:
                rows.append(
                    make_seed_row(
                        seed=seed_val,
                        is_repeat=False,
                        stage=stg,
                        campaign_version=cver,
                        benchmark="babilong_stage0_val",
                        split="val_0k",
                        model_variant=mvar_b,
                        source_path=rel_np,
                        block_size=tmeta.get("block_size", 16),
                        active_params=ap_b,
                        o1_state_bytes=sb_s250,
                        accuracy=tmeta.get("val_0k_acc"),
                    )
                )
            if isinstance(tmeta, dict) and "best_val_comp" in tmeta:
                rows.append(
                    make_seed_row(
                        seed=seed_val,
                        is_repeat=False,
                        stage=stg,
                        campaign_version=cver,
                        benchmark="babilong_stage0_val",
                        split="val_composite",
                        model_variant=mvar_b,
                        source_path=rel_np,
                        block_size=tmeta.get("block_size", 16),
                        active_params=ap_b,
                        o1_state_bytes=sb_s250,
                        accuracy=tmeta.get("best_val_comp"),
                    )
                )

        bb5 = p5.get("s_250k_babilong", {})
        if isinstance(bb5, dict):
            if "dualspeed" in bb5 or "standard" in bb5:
                for sub_arm_k, default_mvar in [("dualspeed", imm_model), ("standard", "IMM-Standard")]:
                    sub_b = bb5.get(sub_arm_k)
                    if isinstance(sub_b, dict) and "val_short_acc" in sub_b:
                        _append_p5_bb_seed(sub_b, sub_b.get("arm", default_mvar))
            elif "val_short_acc" in bb5:
                _append_p5_bb_seed(bb5, imm_model)

    rows.sort(
        key=lambda r: (
            r["campaign_version"],
            r["stage"],
            r["benchmark"],
            r["split"],
            r["model_variant"],
            int(r["seed"]),
            r["is_repeat"],
            r["source_path"],
        )
    )
    return rows


def make_kernel_row(
    *,
    campaign_version: str,
    kernel_name: str,
    model_variant: str,
    device_label: str,
    source_path: str,
    tier: Any = None,
    compute_cap: Any = None,
    precision_mode: Any = None,
    block_size: Any = None,
    batch_size: Any = None,
    seq_len_tokens: Any = None,
    n_blocks: Any = None,
    h_cab: Any = None,
    l_cab: Any = None,
    active_params: Any = None,
    o1_state_bytes: Any = None,
    latency_ms: Any = None,
    speedup_vs_baseline: Any = None,
    memory_mb: Any = None,
    bwd_smem_bytes: Any = None,
    max_fwd_diff: Any = None,
    max_rel_grad_err: Any = None,
    min_cos: Any = None,
    repeat_diff: Any = None,
    parity_pass: Any = None,
) -> dict[str, str]:
    return {
        "campaign_version": fmt_str(campaign_version),
        "kernel_name": fmt_str(kernel_name),
        "model_variant": fmt_str(model_variant),
        "tier": fmt_str(tier),
        "device_label": normalize_device(device_label),
        "compute_cap": fmt_str(compute_cap),
        "precision_mode": fmt_str(precision_mode),
        "block_size": fmt_int(block_size),
        "batch_size": fmt_int(batch_size),
        "seq_len_tokens": fmt_int(seq_len_tokens),
        "n_blocks": fmt_int(n_blocks),
        "h_cab": fmt_int(h_cab),
        "l_cab": fmt_int(l_cab),
        "active_params": fmt_int(active_params),
        "o1_state_bytes": fmt_int(o1_state_bytes),
        "latency_ms": fmt_num(latency_ms),
        "speedup_vs_baseline": fmt_num(speedup_vs_baseline),
        "memory_mb": fmt_num(memory_mb),
        "bwd_smem_bytes": fmt_int(bwd_smem_bytes),
        "max_fwd_diff": fmt_num(max_fwd_diff),
        "max_rel_grad_err": fmt_num(max_rel_grad_err),
        "min_cos": fmt_num(min_cos),
        "repeat_diff": fmt_num(repeat_diff),
        "parity_pass": fmt_bool(parity_pass),
        "source_path": source_path,
    }


def collect_kernel_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    # 1. public/data/imm_kernels/baseline_profile_seed209.json
    rel_bp = "public/data/imm_kernels/baseline_profile_seed209.json"
    bp = load_json_rel(rel_bp)
    if isinstance(bp, dict):
        dev = bp.get("device", "RTX_3060")
        for grp in ("timing", "fast_timing"):
            for model, sp_map in sorted(bp.get(grp, {}).items()):
                for sp, tm in sorted(sp_map.items()):
                    if not isinstance(tm, dict):
                        continue
                    rows.append(
                        make_kernel_row(
                            campaign_version="v1.16_kernels",
                            kernel_name=f"{grp}_{sp}",
                            model_variant=model,
                            device_label=dev,
                            precision_mode="fp32",
                            batch_size=tm.get("B"),
                            seq_len_tokens=tm.get("T"),
                            latency_ms=tm.get("ms_split"),
                            source_path=rel_bp,
                        )
                    )

    # 2. public/data/imm_kernels/kernel_gate_seed209.json
    rel_kg = "public/data/imm_kernels/kernel_gate_seed209.json"
    kg = load_json_rel(rel_kg)
    if isinstance(kg, dict):
        dev = kg.get("device", "RTX_3060")
        for arm, s5m in sorted(kg.get("s5_timing", {}).items()):
            verdict_arm = kg.get("verdict", {}).get(arm)
            for sp, tm in sorted(s5m.items()):
                if not isinstance(tm, dict):
                    continue
                t_ref = tm.get("t_ref_ms")
                t_fast = tm.get("t_fast_ms")
                spdup = (t_ref / t_fast) if (t_ref and t_fast) else None
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.16_kernels",
                        kernel_name=f"kernel_gate_{sp}",
                        model_variant=arm,
                        device_label=dev,
                        precision_mode="fp32",
                        latency_ms=t_fast,
                        speedup_vs_baseline=spdup,
                        parity_pass=(verdict_arm == "PASS") if verdict_arm is not None else None,
                        source_path=rel_kg,
                    )
                )

    # 3. v1.17 & v1.18 CUDA parity & timing (seed_51_cuda.json)
    for ver_tag, rel_cuda in [
        ("v1.17:3", "public/data/v1_17_core/seed_51_cuda.json"),
        ("v1.18:3", "public/data/v1_18_core/seed_51_cuda.json"),
    ]:
        dc = load_json_rel(rel_cuda)
        if isinstance(dc, dict):
            dev = (dc.get("compute") or {}).get("gpu_name", "RTX_3060")
            for arm, spmap in sorted(dc.get("s1_s4_parity", {}).items()):
                for sp, pm in sorted(spmap.items()):
                    if not isinstance(pm, dict):
                        continue
                    rows.append(
                        make_kernel_row(
                            campaign_version=ver_tag,
                            kernel_name=f"persistent_fwd_{sp}",
                            model_variant=arm,
                            device_label=dev,
                            precision_mode="fp32",
                            o1_state_bytes=pm.get("o1_state_bytes"),
                            latency_ms=pm.get("cuda_min_ms"),
                            speedup_vs_baseline=pm.get("speedup_vs_eager"),
                            max_fwd_diff=pm.get("max_logit_diff"),
                            parity_pass=(pm.get("argmax_mismatch_all") == 0 and pm.get("nan_inf_count") == 0),
                            source_path=rel_cuda,
                        )
                    )

    # 4. v1.20 backward CUDA benchmark (RTX 3060 & RTX 5070)
    for rel_bwd in [
        "public/data/v1_20_bwd/bench_bwd_1_20_2_rtx3060.json",
        "public/data/v1_20_bwd/bench_bwd_1_20_2_rtx5070.json",
    ]:
        db = load_json_rel(rel_bwd)
        if not isinstance(db, dict):
            continue
        dev = (db.get("device") or {}).get("gpu_name", db.get("gpu_tag"))
        for cfg_k, cmap in sorted(db.get("sweep", {}).items()):
            spdups = cmap.get("speedups", {})
            for arm, am in sorted(cmap.items()):
                if arm == "speedups" or not isinstance(am, dict) or am.get("oom"):
                    continue
                spdup = None
                if arm == "IMM-I1_cuda":
                    spdup = spdups.get("IMM-I1_cuda_vs_eager")
                elif arm == "IMM-BilinearZeroScaffold_cuda":
                    spdup = spdups.get("IMM-BilinearZeroScaffold_cuda_vs_eager")
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.20:2",
                        kernel_name=f"bwd_sweep_{cfg_k}",
                        model_variant=arm,
                        device_label=dev,
                        precision_mode="fp32",
                        batch_size=am.get("batch_size"),
                        seq_len_tokens=am.get("t_tok"),
                        n_blocks=am.get("t_blk"),
                        latency_ms=am.get("step_ms"),
                        speedup_vs_baseline=spdup,
                        memory_mb=am.get("peak_vram_mib"),
                        source_path=rel_bwd,
                    )
                )
        ss = db.get("stride_scaling", {})
        bs_ss = ss.get("batch_size")
        t_blk_ss = ss.get("t_blk")
        parity_ss = ss.get("parity", {})
        for stride_k, sm in sorted(ss.get("by_stride", {}).items()):
            pk = f"C{stride_k}_vs_C16"
            pm = parity_ss.get(pk, {}) if isinstance(parity_ss.get(pk), dict) else {}
            rows.append(
                make_kernel_row(
                    campaign_version="v1.20:2",
                    kernel_name=f"bwd_stride_C{stride_k}",
                    model_variant="IMM-BilinearZeroScaffold_cuda",
                    device_label=dev,
                    precision_mode="fp32",
                    batch_size=bs_ss,
                    n_blocks=t_blk_ss,
                    latency_ms=sm.get("step_ms"),
                    memory_mb=sm.get("peak_vram_mib"),
                    max_fwd_diff=pm.get("fwd_max_diff"),
                    max_rel_grad_err=pm.get("bwd_max_rel_diff"),
                    min_cos=pm.get("bwd_min_cos"),
                    parity_pass=True if pm else None,
                    source_path=rel_bwd,
                )
            )

    # 5. v1.21 kernel_self_test_snap.json & kernel_self_test_gdn.json + core_bench_rtx3060
    rel_ks = "public/data/v1_21_snap/kernel_self_test_snap.json"
    dks = load_json_rel(rel_ks)
    if isinstance(dks, dict):
        for dev_k, dm in sorted(dks.items()):
            cap = dm.get("capability")
            cap_str = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            smem = dm.get("smem_budget", {})
            rep_diff = (dm.get("stride_and_repeat") or {}).get("repeat_diff")
            for idx, cp in enumerate(dm.get("cabinet_parity", [])):
                h_str = str(cp.get("H_cab", ""))
                h_num = int(h_str.replace("H", "")) if h_str.startswith("H") and h_str[1:].isdigit() else None
                c_val = cp.get("C")
                mode = cp.get("mode", "snap")
                smem_k = f"{mode}_C{c_val}_n1" if mode == "J1" else f"J2_J3_C{c_val}_n1"
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.21:1",
                        kernel_name=f"snap_cabinet_parity_{mode}_case{idx}",
                        model_variant=f"IMM-Snap-{mode}",
                        device_label=dev_k,
                        compute_cap=cap_str,
                        precision_mode="fp32",
                        block_size=c_val,
                        seq_len_tokens=cp.get("T"),
                        h_cab=h_num,
                        bwd_smem_bytes=smem.get(smem_k),
                        max_fwd_diff=cp.get("fwd_diff"),
                        max_rel_grad_err=cp.get("max_rel_grad"),
                        min_cos=cp.get("min_cos"),
                        repeat_diff=rep_diff,
                        parity_pass=True,
                        source_path=rel_ks,
                    )
                )
            for idx, kv in enumerate(dm.get("kv_ring_parity", [])):
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.21:1",
                        kernel_name=f"snap_kv_ring_parity_{kv.get('H_cab')}_{idx}",
                        model_variant="IMM-Snap-KVRing",
                        device_label=dev_k,
                        compute_cap=cap_str,
                        precision_mode="fp32",
                        max_fwd_diff=kv.get("fwd_diff"),
                        max_rel_grad_err=kv.get("max_rel_grad"),
                        min_cos=kv.get("min_cos"),
                        repeat_diff=rep_diff,
                        parity_pass=True,
                        source_path=rel_ks,
                    )
                )
            sb = dm.get("speed_benchmarks", {})
            for sk, ms in sorted(sb.items()):
                if not sk.endswith("_ms"):
                    continue
                m = re.match(r"^([A-Za-z0-9]+)_B(\d+)_H(\d+)_T(\d+)_ms$", sk)
                if m:
                    mv, bs_v, h_v, t_v = m.groups()
                    rows.append(
                        make_kernel_row(
                            campaign_version="v1.21:1",
                            kernel_name=f"snap_speed_{mv}_T{t_v}",
                            model_variant=mv,
                            device_label=dev_k,
                            compute_cap=cap_str,
                            precision_mode="fp32",
                            batch_size=int(bs_v),
                            seq_len_tokens=int(t_v),
                            h_cab=int(h_v),
                            latency_ms=ms,
                            source_path=rel_ks,
                        )
                    )

    rel_kgdn = "public/data/v1_21_snap/kernel_self_test_gdn.json"
    dkg = load_json_rel(rel_kgdn)
    if isinstance(dkg, dict):
        for dev_k, dm in sorted(dkg.items()):
            cap = dm.get("capability")
            cap_str = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            for idx, pt in enumerate(dm.get("parity_tests", [])):
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.21:1",
                        kernel_name=f"gdn_parity_case{idx}",
                        model_variant="GatedDeltaNet-CUDA",
                        device_label=dev_k,
                        compute_cap=cap_str,
                        precision_mode="fp32",
                        seq_len_tokens=pt.get("T"),
                        h_cab=pt.get("n_head"),
                        max_fwd_diff=pt.get("fwd_diff"),
                        max_rel_grad_err=pt.get("worst_rel_grad"),
                        min_cos=pt.get("lo_cos"),
                        parity_pass=True,
                        source_path=rel_kgdn,
                    )
                )
            for sb in dm.get("speed_benchmarks", []):
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.21:1",
                        kernel_name=f"gdn_speed_T{sb.get('T')}",
                        model_variant="GatedDeltaNet-CUDA",
                        device_label=dev_k,
                        compute_cap=cap_str,
                        precision_mode="fp32",
                        batch_size=sb.get("B"),
                        seq_len_tokens=sb.get("T"),
                        h_cab=sb.get("H"),
                        latency_ms=sb.get("cuda_ms"),
                        speedup_vs_baseline=sb.get("speedup"),
                        source_path=rel_kgdn,
                    )
                )

    rel_21_sum = "public/data/v1_21_snap/v1_21_summary.json"
    d21 = load_json_rel(rel_21_sum)
    if isinstance(d21, dict):
        cb = d21.get("core_benches", {}).get("core_bench_rtx3060", {})
        dev = (cb.get("device") or {}).get("gpu_name", "RTX_3060")
        for cfg_k, cmap in sorted(cb.get("sweep", {}).items()):
            for arm, am in sorted(cmap.items()):
                if not isinstance(am, dict) or am.get("oom"):
                    continue
                ap_v = (am.get("params") or {}).get("non_emb")
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.21:1",
                        kernel_name=f"core_bench_{cfg_k}",
                        model_variant=arm,
                        tier="Core_88k",
                        device_label=dev,
                        precision_mode="fp32",
                        batch_size=am.get("batch_size"),
                        seq_len_tokens=am.get("t_len"),
                        active_params=ap_v,
                        latency_ms=am.get("step_ms"),
                        memory_mb=am.get("peak_vram_mib"),
                        source_path=rel_21_sum,
                    )
                )

    # 6. v1.22 single_query_32k_bench
    rel_22 = "public/data/v1_22_scale/v1_22_summary.json"
    d22 = load_json_rel(rel_22)
    if isinstance(d22, dict):
        for tier, td in sorted(d22.get("tiers", {}).items()):
            cfg = td.get("tier_cfg", {})
            tr = td.get("train_arms", {})
            for arm, bm in sorted(td.get("single_query_32k_bench", {}).items()):
                if not isinstance(bm, dict):
                    continue
                ap_v = ((tr.get(arm) or {}).get("param_counts") or {}).get("non_emb")
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.22:2",
                        kernel_name="single_query_32k_eval",
                        model_variant=arm,
                        tier=tier,
                        device_label="RTX_5070",
                        precision_mode="fp32",
                        block_size=8,
                        batch_size=1,
                        seq_len_tokens=32768,
                        n_blocks=4096,
                        h_cab=cfg.get("H_cab"),
                        l_cab=cfg.get("L_cab"),
                        active_params=ap_v,
                        o1_state_bytes=bm.get("o1_state_bytes"),
                        latency_ms=(bm.get("ms_per_query") or {}).get("mean"),
                        memory_mb=(bm.get("peak_vram_mib") or {}).get("mean"),
                        source_path=rel_22,
                    )
                )

    # 7. v1.23, v1.24, v1.25 napkin_probes
    rel_np23 = "public/data/v1_23_funnel/napkin_probes_1_23.json"
    np23 = load_json_rel(rel_np23)
    if isinstance(np23, dict):
        dev = (np23.get("device") or {}).get("gpu_name", "RTX_5070")
        p2 = np23.get("probe2_32k_latency", {})
        for arm_bs, tm in sorted(p2.get("timings", {}).items()):
            bs_v = tm.get("block_size")
            lblk = tm.get("L_blk")
            arm_clean = re.sub(r"_bs\d+$", "", arm_bs)
            for btag, bs_int in [("B1", 1), ("B4", 4)]:
                bm = tm.get(btag, {})
                if not isinstance(bm, dict) or bm.get("oom"):
                    continue
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.23:0",
                        kernel_name=f"probe2_32k_bs{bs_v}_{btag}",
                        model_variant=arm_clean,
                        tier="S_250k",
                        device_label=dev,
                        precision_mode="fp32",
                        block_size=bs_v,
                        batch_size=bs_int,
                        seq_len_tokens=32768,
                        n_blocks=lblk,
                        latency_ms=bm.get("ms_per_query"),
                        speedup_vs_baseline=tm.get(f"speedup_vs_v122_{btag}"),
                        memory_mb=bm.get("peak_vram_mib"),
                        parity_pass=np23.get("all_probes_passed"),
                        source_path=rel_np23,
                    )
                )

    tier_prefix_map_v24_25 = {
        "Core88k": "Core_88k",
        "S250k": "S_250k",
        "M1M": "M_1M",
        "L4M": "L_4M",
        "XL10M": "XL_10M",
    }
    for cver, rel_np, model_lbl in [
        ("v1.24:0", "public/data/v1_24_stack/napkin_probes_1_24.json", "IMM-v124"),
        ("v1.25:0", "public/data/v1_25_homotopy/napkin_probes_1_25.json", "IMM-v125"),
    ]:
        npd = load_json_rel(rel_np)
        if not isinstance(npd, dict):
            continue
        dev = (npd.get("device") or {}).get("gpu_name", "RTX_5070")
        p4 = npd.get("probe4_parity_o1_and_32k", {})
        iso = p4.get("iso_params", {})
        o1b = p4.get("o1_bytes", {})
        for key_name, am in sorted(p4.get("timings_32k", {}).items()):
            if not isinstance(am, dict):
                continue
            pref, arm = (key_name.split("_", 1) + [""])[:2]
            tier = tier_prefix_map_v24_25.get(pref, "NA")
            t_params = iso.get(tier, {}) if isinstance(iso, dict) else {}
            t_o1 = o1b.get(tier) if isinstance(o1b, dict) else None
            bs_v = am.get("block_size")
            lblk = am.get("L_blk")
            ap_v = ((t_params.get(arm) or {}).get("non_emb")) if isinstance(t_params, dict) else None
            sb = t_o1 if (isinstance(t_o1, int) and arm == model_lbl) else None
            for btag, bs_int in [("B1", 1), ("B4", 4)]:
                bm = am.get(btag, {})
                if not isinstance(bm, dict) or bm.get("oom"):
                    continue
                spdup = p4.get("l4m_b1_speedup_vs_v124") if (tier == "L_4M" and btag == "B1" and arm == model_lbl) else None
                rows.append(
                    make_kernel_row(
                        campaign_version=cver,
                        kernel_name=f"probe4_32k_{tier}_{btag}",
                        model_variant=arm,
                        tier=tier,
                        device_label=dev,
                        precision_mode="fp32",
                        block_size=bs_v,
                        batch_size=bs_int,
                        seq_len_tokens=32768,
                        n_blocks=lblk,
                        active_params=ap_v,
                        o1_state_bytes=sb,
                        latency_ms=bm.get("ms_per_query"),
                        speedup_vs_baseline=spdup,
                        memory_mb=bm.get("peak_vram_mib"),
                        max_fwd_diff=p4.get("cuda_vs_eager_mean_diff") if arm == model_lbl else None,
                        repeat_diff=p4.get("repeat_diff") if arm == model_lbl else None,
                        parity_pass=p4.get("passed"),
                        source_path=rel_np,
                    )
                )

    # 8. v1.24 & v1.25 live dual-GPU CUDA parity audits
    for cver, rel_vfy, mname in [
        ("v1.24:1", "public/data/verify_v1_24_1_micropool.json", "IMM-v124-CUDA"),
        ("v1.25:1", "public/data/verify_v1_25_1_micropool.json", "IMM-v125-CUDA"),
    ]:
        dv = load_json_rel(rel_vfy)
        if not isinstance(dv, dict):
            continue
        dual = dv.get("live_cuda_parity_dual_gpu", {})
        for _, gm in sorted(dual.items()):
            if not isinstance(gm, dict):
                continue
            dev = gm.get("device_name")
            cap = gm.get("capability")
            cap_str = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            rows.append(
                make_kernel_row(
                    campaign_version=cver,
                    kernel_name="live_cuda_parity_summary",
                    model_variant=mname,
                    device_label=dev,
                    compute_cap=cap_str,
                    precision_mode="fp32",
                    o1_state_bytes=gm.get("o1_state_bytes_h6_l2") or gm.get("o1_state_bytes_per_head"),
                    latency_ms=gm.get("t2048_b1_h6_l2_fwd_bwd_ms"),
                    bwd_smem_bytes=gm.get("bwd_smem_bytes"),
                    max_fwd_diff=gm.get("max_fwd_diff"),
                    max_rel_grad_err=gm.get("max_rel_grad_err"),
                    min_cos=gm.get("min_cos"),
                    repeat_diff=gm.get("repeat_diff"),
                    parity_pass=True,
                    source_path=rel_vfy,
                )
            )
            for idx, cm in enumerate(gm.get("cases", [])):
                rows.append(
                    make_kernel_row(
                        campaign_version=cver,
                        kernel_name=f"live_cuda_parity_H{cm.get('H')}_T{cm.get('T')}_{idx}",
                        model_variant=mname,
                        device_label=dev,
                        compute_cap=cap_str,
                        precision_mode="fp32",
                        seq_len_tokens=cm.get("T"),
                        h_cab=cm.get("H"),
                        bwd_smem_bytes=gm.get("bwd_smem_bytes"),
                        max_fwd_diff=cm.get("fwd_diff"),
                        max_rel_grad_err=cm.get("rel_grad"),
                        min_cos=cm.get("cos"),
                        repeat_diff=gm.get("repeat_diff"),
                        parity_pass=True,
                        source_path=rel_vfy,
                    )
                )

    # 9. v1.26..v1.36 32k throughput & dual-GPU parity audits
    tier_prefix_map = {
        "S250k": ("S_250k", 2, 2),
        "M1M": ("M_1M", 4, 2),
        "L4M": ("L_4M", 4, 2),
        "XL10M": ("XL_10M", 8, 2),
    }
    for cver, rel_np, imm_lbl in [
        ("v1.26:0", "public/data/v1_26_unify/napkin_probes_1_26.json", "IMM-v126"),
        ("v1.27:0", "public/data/v1_27_single_kernel/napkin_probes_1_27.json", "IMM-v127"),
        ("v1.28:0", "public/data/v1_28_serial_kernel/napkin_probes_1_28.json", "IMM-v128"),
        ("v1.29:0", "public/data/v1_29_marshal_clicker/napkin_probes_1_29.json", "IMM-v129"),
        ("v1.30:0", "public/data/v1_30_bar_marshal/napkin_probes_1_30.json", "IMM-v130"),
        ("v1.31:0", "public/data/v1_31_dualspeed_scaling/napkin_probes_1_31.json", "IMM-DualSpeed"),
        ("v1.32:0", "public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json", "IMM-DualSpeed"),
        ("v1.33:0", "public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json", "IMM-DualSpeed"),
        ("v1.34:0", "public/data/v1_34_fade_scaling/napkin_probes_1_34.json", "IMM-DualSpeed"),
        ("v1.35:0", "public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json", "IMM-DualSpeed"),
        ("v1.36:0", "public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json", "IMM-DualSpeed"),
    ]:
        npd = load_json_rel(rel_np)
        if not isinstance(npd, dict):
            continue
        p3 = npd.get("probe3_parity_o1_and_32k", {})
        dev32 = p3.get("bench_device") or p3.get("bench_device_rtx3060") or (npd.get("device") or {}).get("gpu_name", "RTX_3060")
        iso = p3.get("iso_params", {})
        o1b = p3.get("o1_bytes", {})

        def _append_32k_timings(timings_dict: dict[str, Any], dev_label: str) -> None:
            for key_name, am in sorted(timings_dict.items()):
                if not isinstance(am, dict):
                    continue
                pref, arm = (key_name.split("_", 1) + [""])[:2]
                tier, h_def, l_def = tier_prefix_map.get(pref, ("NA", None, None))
                if tier == "L_4M" and cver in ("v1.34:0", "v1.35:0", "v1.36:0"):
                    h_def = 6
                ap_v = ((iso.get(tier) or {}).get(arm) or {}).get("non_emb")
                is_imm_target = arm == imm_lbl
                sb = o1b.get(tier) if (isinstance(o1b, dict) and is_imm_target) else None
                for btag, bs_int in [("B1", 1), ("B4", 4)]:
                    bm = am.get(btag, {})
                    if not isinstance(bm, dict) or bm.get("oom"):
                        continue
                    rows.append(
                        make_kernel_row(
                            campaign_version=cver,
                            kernel_name=f"probe3_32k_{tier}_{btag}",
                            model_variant=arm,
                            tier=tier,
                            device_label=dev_label,
                            precision_mode="fp32",
                            block_size=am.get("block_size"),
                            batch_size=bs_int,
                            seq_len_tokens=32768,
                            n_blocks=am.get("L_blk"),
                            h_cab=h_def if is_imm_target else None,
                            l_cab=l_def if is_imm_target else None,
                            active_params=ap_v,
                            o1_state_bytes=sb,
                            latency_ms=bm.get("ms_per_query"),
                            memory_mb=bm.get("peak_vram_mib"),
                            max_fwd_diff=p3.get("cuda_vs_eager_mean_diff") if is_imm_target else None,
                            repeat_diff=p3.get("repeat_diff") if is_imm_target else None,
                            parity_pass=p3.get("passed"),
                            source_path=rel_np,
                        )
                    )

        if isinstance(p3.get("timings_32k"), dict):
            _append_32k_timings(p3["timings_32k"], dev32)
        if isinstance(p3.get("rtx3060_l4m_32k"), dict):
            _append_32k_timings({f"L4M_{imm_lbl}": p3["rtx3060_l4m_32k"]}, dev32)
        if isinstance(p3.get("timings_32k_cuda0"), dict):
            dev_c0 = p3.get("cuda0_ref_device", "RTX_5070")
            _append_32k_timings(p3["timings_32k_cuda0"], dev_c0)

    rel_np26 = "public/data/v1_26_unify/napkin_probes_1_26.json"
    np26 = load_json_rel(rel_np26)
    if isinstance(np26, dict):
        kp26 = (np26.get("probe2_mup_grads_and_lam") or {}).get("kernel_parity", {})
        dev26 = kp26.get("device_name", "RTX_3060")
        cap26 = kp26.get("capability")
        cap26_s = f"{cap26[0]}.{cap26[1]}" if isinstance(cap26, list) and len(cap26) >= 2 else fmt_str(cap26)
        rep_op1 = (kp26.get("repeat_and_stride") or {}).get("op1_repeat_diff")
        rep_op2 = (kp26.get("repeat_and_stride") or {}).get("op2_repeat_diff")
        for idx, cp in enumerate(kp26.get("op1_parity", [])):
            h_s = str(cp.get("H", ""))
            h_n = int(h_s[1:]) if h_s.startswith("H") and h_s[1:].isdigit() else None
            rows.append(
                make_kernel_row(
                    campaign_version="v1.26:0",
                    kernel_name=f"op1_parity_{h_s}_T{cp.get('T')}_C{cp.get('C')}_{idx}",
                    model_variant="IMM-v126-Op1",
                    device_label=dev26,
                    compute_cap=cap26_s,
                    precision_mode="fp32",
                    block_size=cp.get("C"),
                    seq_len_tokens=cp.get("T"),
                    h_cab=h_n,
                    max_fwd_diff=cp.get("fwd_diff"),
                    max_rel_grad_err=cp.get("max_rel_grad"),
                    min_cos=cp.get("min_cos"),
                    repeat_diff=rep_op1,
                    parity_pass=True,
                    source_path=rel_np26,
                )
            )
        for idx, cp in enumerate(kp26.get("op2_parity", [])):
            h_s = str(cp.get("H", ""))
            h_n = int(h_s[1:]) if h_s.startswith("H") and h_s[1:].isdigit() else None
            rows.append(
                make_kernel_row(
                    campaign_version="v1.26:0",
                    kernel_name=f"op2_parity_{h_s}_T{cp.get('T')}_{idx}",
                    model_variant="IMM-v126-Op2",
                    device_label=dev26,
                    compute_cap=cap26_s,
                    precision_mode="fp32",
                    seq_len_tokens=cp.get("T"),
                    h_cab=h_n,
                    max_fwd_diff=cp.get("fwd_diff"),
                    max_rel_grad_err=cp.get("max_rel_grad"),
                    min_cos=cp.get("min_cos"),
                    repeat_diff=rep_op2,
                    parity_pass=True,
                    source_path=rel_np26,
                )
            )

    rel_v26 = "public/data/verify_v1_26_0_stage0.json"
    dv26 = load_json_rel(rel_v26)
    if isinstance(dv26, dict):
        for _, gm in sorted((dv26.get("live_cuda_parity_dual_gpu") or {}).items()):
            if not isinstance(gm, dict):
                continue
            dev = gm.get("device_name")
            cap = gm.get("capability")
            cap_s = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            for kname, mvar, fwd_k, rel_k, cos_k, lat_v, o1_v in [
                ("live_dual_gpu_op1_summary", "IMM-v126-Op1", "op1_fwd_max", "op1_rel_grad_max", "op1_cos_min", gm.get("latency_t2048_b1_h4_l2_ms_per_q"), gm.get("o1_state_bytes_h4_l2")),
                ("live_dual_gpu_op2_summary", "IMM-v126-Op2", "op2_fwd_max", "op2_rel_grad_max", "op2_cos_min", None, None),
                ("live_dual_gpu_j2_beta1_summary", "IMM-v126-J2Limit", "j2_beta1_fwd_diff", "j2_beta1_rel_grad", "j2_beta1_min_cos", None, None),
            ]:
                rows.append(
                    make_kernel_row(
                        campaign_version="v1.26:0",
                        kernel_name=kname,
                        model_variant=mvar,
                        device_label=dev,
                        compute_cap=cap_s,
                        precision_mode="fp32",
                        batch_size=1 if lat_v is not None else None,
                        seq_len_tokens=2048 if lat_v is not None else None,
                        h_cab=4 if o1_v is not None else None,
                        l_cab=2 if o1_v is not None else None,
                        o1_state_bytes=o1_v,
                        latency_ms=lat_v,
                        max_fwd_diff=gm.get(fwd_k),
                        max_rel_grad_err=gm.get(rel_k),
                        min_cos=gm.get(cos_k),
                        repeat_diff=gm.get("repeat_diff"),
                        parity_pass=gm.get("finite"),
                        source_path=rel_v26,
                    )
                )

    rel_v27 = "public/data/verify_v1_27_0_stage0.json"
    dv27 = load_json_rel(rel_v27)
    if isinstance(dv27, dict):
        o1_h4_l2 = (dv27.get("C2_ast_and_unification") or {}).get("compute_o1_state_bytes_v127_4_2")
        for _, gm in sorted((dv27.get("C3_dual_gpu_live_parity") or {}).items()):
            if not isinstance(gm, dict):
                continue
            dev = gm.get("device_name")
            cap = gm.get("capability")
            cap_s = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            smem_c16 = (gm.get("smem") or {}).get("bwd_dynamic_smem_c16")
            rows.append(
                make_kernel_row(
                    campaign_version="v1.27:0",
                    kernel_name="live_dual_gpu_fp64_parity",
                    model_variant="IMM-v127-SingleKernel",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=4,
                    l_cab=2,
                    o1_state_bytes=o1_h4_l2,
                    bwd_smem_bytes=smem_c16,
                    max_fwd_diff=gm.get("fp64_max_fwd"),
                    max_rel_grad_err=gm.get("fp64_max_rel_grad"),
                    min_cos=gm.get("fp64_min_cos"),
                    repeat_diff=gm.get("kernel_repeat_diff"),
                    parity_pass=(gm.get("nan_inf_count") == 0 and gm.get("oom_count") == 0),
                    source_path=rel_v27,
                )
            )
            for jkey, jname in [("init_none", "j2_a1_limit_t32_init_none"), ("with_init", "j2_a1_limit_t32_with_init")]:
                jm = (gm.get("j2_a1_limit_t32") or {}).get(jkey, {})
                if isinstance(jm, dict) and "fwd_diff" in jm:
                    rows.append(
                        make_kernel_row(
                            campaign_version="v1.27:0",
                            kernel_name=jname,
                            model_variant="IMM-v127-J2Limit",
                            device_label=dev,
                            compute_cap=cap_s,
                            precision_mode="fp32",
                            seq_len_tokens=32,
                            bwd_smem_bytes=smem_c16,
                            max_fwd_diff=jm.get("fwd_diff"),
                            max_rel_grad_err=jm.get("max_rel_grad"),
                            min_cos=jm.get("min_cos"),
                            repeat_diff=gm.get("kernel_repeat_diff"),
                            parity_pass=True,
                            source_path=rel_v27,
                        )
                    )
            rows.append(
                make_kernel_row(
                    campaign_version="v1.27:0",
                    kernel_name="model_s250k_cuda_vs_eager",
                    model_variant="IMM-v127",
                    tier="S_250k",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=2,
                    l_cab=2,
                    o1_state_bytes=8320,
                    max_fwd_diff=gm.get("model_s250k_cuda_vs_eager_max_diff"),
                    repeat_diff=gm.get("model_s250k_repeat_fwd_diff"),
                    parity_pass=True,
                    source_path=rel_v27,
                )
            )
            rows.append(
                make_kernel_row(
                    campaign_version="v1.27:0",
                    kernel_name="model_core88k_cuda_vs_eager",
                    model_variant="IMM-v127-Core",
                    tier="Core_88k",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=1,
                    l_cab=1,
                    o1_state_bytes=2080,
                    max_fwd_diff=gm.get("model_core_cuda_vs_eager_diff"),
                    repeat_diff=gm.get("model_core_repeat_fwd_diff"),
                    parity_pass=True,
                    source_path=rel_v27,
                )
            )

    rel_v28 = "public/data/verify_v1_28_0_stage0.json"
    dv28 = load_json_rel(rel_v28)
    if isinstance(dv28, dict):
        c2_28 = dv28.get("C2_ast_and_unification") or {}
        o1_h4_l2_28 = c2_28.get("compute_o1_state_bytes_v128_4_2")
        o1_tiers_28 = c2_28.get("o1_tiers") or {}
        for _, gm in sorted((dv28.get("C3_dual_gpu_live_parity") or {}).items()):
            if not isinstance(gm, dict):
                continue
            dev = gm.get("device_name")
            cap = gm.get("capability")
            cap_s = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            smem_c16 = (gm.get("smem") or {}).get("bwd_dynamic_smem_c16")
            rows.append(
                make_kernel_row(
                    campaign_version="v1.28:0",
                    kernel_name="live_dual_gpu_fp64_parity",
                    model_variant="IMM-v128-SingleKernel",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=4,
                    l_cab=2,
                    o1_state_bytes=o1_h4_l2_28,
                    bwd_smem_bytes=smem_c16,
                    max_fwd_diff=gm.get("fp64_max_fwd"),
                    max_rel_grad_err=gm.get("fp64_max_rel_grad"),
                    min_cos=gm.get("fp64_min_cos"),
                    repeat_diff=gm.get("kernel_repeat_diff"),
                    parity_pass=(gm.get("nan_inf_count") == 0 and gm.get("oom_count") == 0),
                    source_path=rel_v28,
                )
            )
            for jkey, jname in [("init_none", "j2_a1_limit_t32_init_none"), ("with_init", "j2_a1_limit_t32_with_init")]:
                jm = (gm.get("j2_a1_limit_t32") or {}).get(jkey, {})
                if isinstance(jm, dict) and ("vhat_abs" in jm or "mut_abs" in jm):
                    fwd_max_j2 = max(
                        float(jm[k]) for k in ("vhat_abs", "mut_abs", "lamt_rel") if k in jm and jm[k] is not None
                    )
                    rows.append(
                        make_kernel_row(
                            campaign_version="v1.28:0",
                            kernel_name=jname,
                            model_variant="IMM-v128-J2Limit",
                            device_label=dev,
                            compute_cap=cap_s,
                            precision_mode="fp32",
                            seq_len_tokens=32,
                            bwd_smem_bytes=smem_c16,
                            max_fwd_diff=fwd_max_j2,
                            max_rel_grad_err=jm.get("max_rel_grad"),
                            min_cos=jm.get("min_cos"),
                            repeat_diff=gm.get("kernel_repeat_diff"),
                            parity_pass=True,
                            source_path=rel_v28,
                        )
                    )
            rows.append(
                make_kernel_row(
                    campaign_version="v1.28:0",
                    kernel_name="model_s250k_cuda_vs_eager",
                    model_variant="IMM-v128",
                    tier="S_250k",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=2,
                    l_cab=2,
                    o1_state_bytes=o1_tiers_28.get("S_250k", 8336),
                    max_fwd_diff=gm.get("model_s250k_cuda_vs_eager_max_diff"),
                    repeat_diff=gm.get("model_s250k_repeat_fwd_diff"),
                    parity_pass=True,
                    source_path=rel_v28,
                )
            )
            rows.append(
                make_kernel_row(
                    campaign_version="v1.28:0",
                    kernel_name="model_core88k_cuda_vs_eager",
                    model_variant="IMM-v128-Core",
                    tier="Core_88k",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=1,
                    l_cab=1,
                    o1_state_bytes=o1_tiers_28.get("Core_88k", 2084),
                    max_fwd_diff=gm.get("model_core_cuda_vs_eager_diff"),
                    repeat_diff=gm.get("model_core_repeat_fwd_diff"),
                    parity_pass=True,
                    source_path=rel_v28,
                )
            )

    for cver_v, rel_v, m_single, m_j2, m_s250, m_core in [
        ("v1.29:0", "public/data/verify_v1_29_0_stage0.json", "IMM-v129-SingleKernel", "IMM-v129-J2Limit", "IMM-v129", "IMM-v129-Core"),
        ("v1.30:0", "public/data/verify_v1_30_0_stage0.json", "IMM-v130-SingleKernel", "IMM-v130-J2Limit", "IMM-v130", "IMM-v130-Core"),
    ]:
        dv = load_json_rel(rel_v)
        if not isinstance(dv, dict):
            continue
        c2_v = dv.get("C2_ast_unification") or {}
        o1_h4_l2_v = c2_v.get("o1_h4_l2_bytes")
        o1_tiers_v = c2_v.get("o1_by_tier") or {}
        for _, gm in sorted((dv.get("C3_live_dual_gpu") or {}).items()):
            if not isinstance(gm, dict):
                continue
            dev = gm.get("device")
            cap = gm.get("capability")
            cap_s = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            rows.append(
                make_kernel_row(
                    campaign_version=cver_v,
                    kernel_name="live_dual_gpu_fp64_parity",
                    model_variant=m_single,
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=4,
                    l_cab=2,
                    o1_state_bytes=o1_h4_l2_v,
                    max_fwd_diff=gm.get("fp64_max_fwd"),
                    max_rel_grad_err=gm.get("fp64_max_rel_grad"),
                    min_cos=gm.get("fp64_min_cos"),
                    repeat_diff=gm.get("kernel_repeat_diff"),
                    parity_pass=True,
                    source_path=rel_v,
                )
            )
            for jkey, jname in [("init_none", "j2_a1_limit_t32_init_none"), ("with_init", "j2_a1_limit_t32_with_init")]:
                jm = (gm.get("j2_a1_limit") or {}).get(jkey, {})
                if isinstance(jm, dict) and ("vhat_abs" in jm or "mut_abs" in jm):
                    fwd_max_j2 = max(
                        float(jm[k]) for k in ("vhat_abs", "mut_abs", "lamt_rel") if k in jm and jm[k] is not None
                    )
                    rows.append(
                        make_kernel_row(
                            campaign_version=cver_v,
                            kernel_name=jname,
                            model_variant=m_j2,
                            device_label=dev,
                            compute_cap=cap_s,
                            precision_mode="fp32",
                            seq_len_tokens=32,
                            max_fwd_diff=fwd_max_j2,
                            max_rel_grad_err=jm.get("max_rel_grad"),
                            min_cos=jm.get("min_cos"),
                            repeat_diff=gm.get("kernel_repeat_diff"),
                            parity_pass=True,
                            source_path=rel_v,
                        )
                    )
            rows.append(
                make_kernel_row(
                    campaign_version=cver_v,
                    kernel_name="model_s250k_cuda_vs_eager",
                    model_variant=m_s250,
                    tier="S_250k",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=2,
                    l_cab=2,
                    o1_state_bytes=o1_tiers_v.get("S_250k", 8464),
                    max_fwd_diff=gm.get("s250k_cuda_vs_eager_mean_diff"),
                    repeat_diff=gm.get("s250k_repeat_diff"),
                    parity_pass=True,
                    source_path=rel_v,
                )
            )
            rows.append(
                make_kernel_row(
                    campaign_version=cver_v,
                    kernel_name="model_core88k_cuda_vs_eager",
                    model_variant=m_core,
                    tier="Core_88k",
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=1,
                    l_cab=1,
                    o1_state_bytes=o1_tiers_v.get("Core_88k", 2116),
                    max_fwd_diff=gm.get("core88k_cuda_vs_eager_mean_diff"),
                    repeat_diff=gm.get("core88k_repeat_diff"),
                    parity_pass=True,
                    source_path=rel_v,
                )
            )

    for cver_v, rel_v, m_single, m_j2 in [
        ("v1.31:0", "public/data/verify_v1_31_0_stage0.json", "IMM-v131-SingleKernel", "IMM-v131-J2Limit"),
        ("v1.32:0", "public/data/verify_v1_32_0_stage0.json", "IMM-v132-SingleKernel", "IMM-v132-J2Limit"),
        ("v1.33:0", "public/data/verify_v1_33_0_stage0.json", "IMM-v133-SingleKernel", "IMM-v133-J2Limit"),
        ("v1.35:0", "public/data/verify_v1_35_0_stage0.json", "IMM-v135-SingleKernel", "IMM-v135-J2Limit"),
        ("v1.36:0", "public/data/verify_v1_36_0_stage0.json", "IMM-v136-SingleKernel", "IMM-v136-J2Limit"),
    ]:
        dv = load_json_rel(rel_v)
        if not isinstance(dv, dict):
            continue
        c2_v = (
            dv.get("C2_ast_around_l1_unification_isoparam_o1")
            or dv.get("C2_ast_unification_isoparam_o1")
            or dv.get("ast_isoparam_o1_wiring")
            or {}
        )
        o1_tiers_v = c2_v.get("o1_by_tier") or {}
        o1_h4_l2_v = o1_tiers_v.get("M_1M", 16928)
        gpus_v = (dv.get("C3_live_dual_gpu_and_mup") or dv.get("live_dual_gpu_and_c3_mup") or {}).get("gpus") or {}
        for _, gm in sorted(gpus_v.items()):
            if not isinstance(gm, dict):
                continue
            dev = gm.get("device")
            cap = gm.get("capability")
            cap_s = f"{cap[0]}.{cap[1]}" if isinstance(cap, list) and len(cap) >= 2 else fmt_str(cap)
            rows.append(
                make_kernel_row(
                    campaign_version=cver_v,
                    kernel_name="live_dual_gpu_fp64_parity",
                    model_variant=m_single,
                    device_label=dev,
                    compute_cap=cap_s,
                    precision_mode="fp32",
                    block_size=16,
                    h_cab=4,
                    l_cab=2,
                    o1_state_bytes=o1_h4_l2_v,
                    max_fwd_diff=gm.get("fp64_max_fwd"),
                    max_rel_grad_err=gm.get("fp64_max_rel_grad"),
                    min_cos=gm.get("fp64_min_cos"),
                    repeat_diff=gm.get("dualspeed_repeat_diff", gm.get("kernel_repeat_diff")),
                    parity_pass=True,
                    source_path=rel_v,
                )
            )
            for jkey, jname in [("init_none", "j2_a1_limit_t32_init_none"), ("with_init", "j2_a1_limit_t32_with_init")]:
                jm = (gm.get("j2_a1_limit") or {}).get(jkey, {})
                if isinstance(jm, dict) and ("vhat_abs" in jm or "mut_abs" in jm):
                    fwd_max_j2 = max(
                        float(jm[k]) for k in ("vhat_abs", "mut_abs", "lamt_rel") if k in jm and jm[k] is not None
                    )
                    rows.append(
                        make_kernel_row(
                            campaign_version=cver_v,
                            kernel_name=jname,
                            model_variant=m_j2,
                            device_label=dev,
                            compute_cap=cap_s,
                            precision_mode="fp32",
                            seq_len_tokens=32,
                            max_fwd_diff=fwd_max_j2,
                            max_rel_grad_err=jm.get("max_rel_grad"),
                            min_cos=jm.get("min_cos"),
                            repeat_diff=gm.get("kernel_repeat_diff"),
                            parity_pass=True,
                            source_path=rel_v,
                        )
                    )
            for arm_s250, pm_s250 in sorted((gm.get("s250k_parity") or {}).items()):
                if not isinstance(pm_s250, dict):
                    continue
                rows.append(
                    make_kernel_row(
                        campaign_version=cver_v,
                        kernel_name="model_s250k_cuda_vs_eager",
                        model_variant=arm_s250,
                        tier="S_250k",
                        device_label=dev,
                        compute_cap=cap_s,
                        precision_mode="fp32",
                        block_size=16,
                        h_cab=2,
                        l_cab=2,
                        o1_state_bytes=o1_tiers_v.get("S_250k", 8464),
                        max_fwd_diff=pm_s250.get("cuda_vs_eager_mean_diff"),
                        repeat_diff=pm_s250.get("repeat_diff"),
                        parity_pass=True,
                        source_path=rel_v,
                    )
                )
            for arm_core, pm_core in sorted((gm.get("core88k_parity") or {}).items()):
                if not isinstance(pm_core, dict):
                    continue
                rows.append(
                    make_kernel_row(
                        campaign_version=cver_v,
                        kernel_name="model_core88k_cuda_vs_eager",
                        model_variant=arm_core,
                        tier="Core_88k",
                        device_label=dev,
                        compute_cap=cap_s,
                        precision_mode="fp32",
                        block_size=1,
                        h_cab=1,
                        l_cab=2,
                        o1_state_bytes=o1_tiers_v.get("Core_88k", 4232),
                        max_fwd_diff=pm_core.get("cuda_vs_eager_mean_diff"),
                        repeat_diff=pm_core.get("repeat_diff"),
                        parity_pass=True,
                        source_path=rel_v,
                    )
                )

    rows.sort(
        key=lambda r: (
            r["campaign_version"],
            r["kernel_name"],
            r["model_variant"],
            r["tier"],
            r["device_label"],
            r["seq_len_tokens"],
            r["batch_size"],
            r["source_path"],
        )
    )
    return rows


def collect_training_dynamics_rows() -> list[dict[str, str]]:
    """Harvest v1.27..v1.36 epoch-by-epoch pathway & gradient dynamics from Probe 5 telemetry."""
    rows: list[dict[str, str]] = []
    dyn_specs = [
        ("v1.27:0", "public/data/v1_27_single_kernel/napkin_probes_1_27.json", "IMM-v127", "IMM-v127-Core"),
        ("v1.28:0", "public/data/v1_28_serial_kernel/napkin_probes_1_28.json", "IMM-v128", "IMM-v128-Core"),
        ("v1.29:0", "public/data/v1_29_marshal_clicker/napkin_probes_1_29.json", "IMM-v129", "IMM-v129-Core"),
        ("v1.30:0", "public/data/v1_30_bar_marshal/napkin_probes_1_30.json", "IMM-v130", "IMM-v130-Core"),
        ("v1.31:0", "public/data/v1_31_dualspeed_scaling/napkin_probes_1_31.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1.32:0", "public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1.33:0", "public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1.34:0", "public/data/v1_34_fade_scaling/napkin_probes_1_34.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1.35:0", "public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
        ("v1.36:0", "public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json", "IMM-DualSpeed", "IMM-DualSpeed-Core"),
    ]
    for cver, rel_np, imm_model, imm_core_model in dyn_specs:
        npd = load_json_rel(rel_np)
        if not isinstance(npd, dict):
            continue
        p5 = npd.get("probe5_val_only_benchmark", {})
        seed = p5.get("seed", 209)
        specs = [
            ("core_88k", "statebench_core", "core_4slice_stage0_val", "Core_88k", imm_core_model, "IMM-Standard-Core"),
            ("s_250k_babilong", "babilong", "babilong_stage0_val", "S_250k", imm_model, "IMM-Standard"),
        ]
        for sec_k, regime, bmk, tier, mvar, mvar_std in specs:
            sec = p5.get(sec_k, {})
            if not isinstance(sec, dict):
                continue
            curves_to_emit: list[tuple[str, list[dict[str, Any]]]] = []
            if sec.get("dynamics_curve"):
                curves_to_emit.append((mvar, sec["dynamics_curve"]))
            else:
                for sub_k, def_m in [("dualspeed", mvar), ("standard", mvar_std)]:
                    sub_d = sec.get(sub_k)
                    if isinstance(sub_d, dict) and sub_d.get("dynamics_curve"):
                        curves_to_emit.append((sub_d.get("arm", def_m), sub_d["dynamics_curve"]))
            for cur_mvar, curve in curves_to_emit:
                max_ep = max(int(e["epoch"]) for e in curve)
                for pt in curve:
                    ep = int(pt["epoch"])
                    g_lie = pt.get("grad_rms_lie_monoid")
                    g_wk = pt.get("grad_rms_kv_wk")
                    g_ratio = (float(g_lie) / float(g_wk)) if (g_lie is not None and g_wk not in (None, 0, 0.0)) else None
                    rows.append(
                        {
                            "campaign_version": cver,
                            "regime": regime,
                            "benchmark": bmk,
                            "tier": tier,
                            "seed": fmt_int(seed),
                            "model_variant": cur_mvar,
                            "epoch": fmt_int(ep),
                            "is_final_epoch": fmt_bool(ep == max_ep),
                            "train_loss": fmt_num(pt.get("train_loss")),
                            "val_loss": fmt_num(pt.get("val_loss")),
                            "val_acc": fmt_num(pt.get("val_acc")),
                            "val_0k_acc": fmt_num(pt.get("val_0k_acc")),
                            "val_s1": fmt_num(pt.get("val_S1")),
                            "val_s2": fmt_num(pt.get("val_S2")),
                            "val_s3": fmt_num(pt.get("val_S3")),
                            "val_s4": fmt_num(pt.get("val_S4")),
                            "corpus_dead_slots_frac": fmt_num(pt.get("corpus_dead_slots_frac")),
                            "per_trace_active_slots_mean": fmt_num(pt.get("per_trace_active_slots_mean")),
                            "a_fact_mean": fmt_num(pt.get("a_fact_mean")),
                            "a_distractor_mean": fmt_num(pt.get("a_distractor_mean")),
                            "a_diff": fmt_num(pt.get("a_diff")),
                            "w_kv_mean": fmt_num(pt.get("w_kv_mean")),
                            "gamma_rot_mean": fmt_num(pt.get("gamma_rot_mean")),
                            "pointer_step_rad_mean": fmt_num(pt.get("pointer_step_rad_mean")),
                            "rho_ptr_mean": fmt_num(pt.get("rho_ptr_mean")),
                            "kappa_ptr_mean": fmt_num(pt.get("kappa_ptr_mean")),
                            "occ_total_mean": fmt_num(pt.get("occ_total_mean")),
                            "occ_max_slot_mean": fmt_num(pt.get("occ_max_slot_mean")),
                            "c_marshal_mean": fmt_num(pt.get("c_marshal_mean")),
                            "kappa_marshal_mean": fmt_num(pt.get("kappa_marshal_mean")),
                            "gamma_vip_mean": fmt_num(pt.get("gamma_vip_mean")),
                            "b_open_mean": fmt_num(pt.get("b_open_mean")),
                            "backpressure_p_mean": fmt_num(pt.get("backpressure_p_mean")),
                            "vip_score_fact_mean": fmt_num(pt.get("vip_score_fact_mean")),
                            "vip_score_distractor_mean": fmt_num(pt.get("vip_score_distractor_mean")),
                            "eta_vip_mean": fmt_num(pt.get("eta_vip_mean")),
                            "b_bar_mean": fmt_num(pt.get("b_bar_mean")),
                            "bar_sink_share_fact_mean": fmt_num(pt.get("bar_sink_share_fact_mean")),
                            "bar_sink_share_distractor_mean": fmt_num(pt.get("bar_sink_share_distractor_mean")),
                            "turnover_delta_mean": fmt_num(pt.get("turnover_delta_mean")),
                            "kv_to_lie_coupling_rms": fmt_num(pt.get("kv_to_lie_coupling_rms")),
                            "rms_lie_out": fmt_num(pt.get("rms_lie_out")),
                            "rms_kv_out": fmt_num(pt.get("rms_kv_out")),
                            "lie_to_kv_rms_ratio": fmt_num(pt.get("lie_to_kv_rms_ratio")),
                            "alpha_kv_mean": fmt_num(pt.get("alpha_kv_mean")),
                            "min_eig_lambda": fmt_num(pt.get("min_eig_lambda")),
                            "grad_rms_lie_monoid": fmt_num(g_lie),
                            "grad_rms_iekf_theta_q": fmt_num(pt.get("grad_rms_iekf_theta_q")),
                            "grad_rms_kv_wk": fmt_num(g_wk),
                            "grad_rms_kv_wv": fmt_num(pt.get("grad_rms_kv_wv")),
                            "grad_rms_gate_a": fmt_num(pt.get("grad_rms_gate_a")),
                            "grad_rms_kv2lie": fmt_num(pt.get("grad_rms_kv2lie")),
                            "grad_rms_marshal_vip": fmt_num(pt.get("grad_rms_marshal_vip")),
                            "lie_to_kv_wk_grad_ratio": fmt_num(g_ratio),
                            "source_path": rel_np,
                        }
                    )
    rows.sort(key=lambda r: (r["campaign_version"], r["regime"], r["model_variant"], int(r["epoch"])))
    return rows


def collect_failure_forensics_rows() -> list[dict[str, str]]:
    """Harvest v1.27..v1.36 Stage-0 revision probe verdicts, slot health, and error taxonomy."""
    rows: list[dict[str, str]] = []

    def _base_forensics_row(
        *,
        campaign_version: str = "v1.27:0",
        revision: str,
        probe_id: str,
        regime: str,
        tier: str,
        model_variant: str,
        device_label: str,
        gate_passed: Any,
        funnel_decision: str,
        source_path: str,
        metric_name: str = "NA",
        metric_value: Any = None,
        gate_threshold: Any = None,
        primary_failure_mode: str = "NONE",
        slot_health: dict[str, Any] | None = None,
        error_tax: dict[str, Any] | None = None,
        gate_stats: dict[str, Any] | None = None,
        wall_clock_s: Any = None,
    ) -> dict[str, str]:
        sh = slot_health or {}
        et = error_tax or {}
        gs = gate_stats or {}
        return {
            "campaign_version": campaign_version,
            "revision": revision,
            "probe_id": probe_id,
            "regime": regime,
            "tier": tier,
            "model_variant": model_variant,
            "device_label": normalize_device(device_label),
            "gate_passed": fmt_bool(gate_passed),
            "funnel_decision": funnel_decision,
            "metric_name": metric_name,
            "metric_value": fmt_num(metric_value),
            "gate_threshold": fmt_num(gate_threshold),
            "primary_failure_mode": primary_failure_mode,
            "write_slot_entropy_norm": fmt_num(sh.get("write_slot_entropy_norm")),
            "read_slot_entropy_norm": fmt_num(sh.get("read_slot_entropy_norm")),
            "max_slot_write_share": fmt_num(sh.get("max_slot_write_share")),
            "corpus_dead_slots_frac": fmt_num(sh.get("corpus_dead_slots_frac")),
            "dead_slots_frac": fmt_num(sh.get("dead_slots_frac")),
            "per_trace_active_slots_mean": fmt_num(sh.get("per_trace_active_slots_mean")),
            "key_offdiag_cos_rms": fmt_num(sh.get("key_offdiag_cos_rms")),
            "n_total": fmt_int(et.get("n_total")),
            "n_errors": fmt_int(et.get("n_errors")),
            "err_recency_trap_frac": fmt_num(et.get("err_recency_trap_frac")),
            "err_majority_collapse_frac": fmt_num(et.get("err_majority_collapse_frac")),
            "err_write_retention_miss_frac": fmt_num(et.get("err_write_retention_miss_frac")),
            "err_read_composition_miss_frac": fmt_num(et.get("err_read_composition_miss_frac")),
            "err_unwritten_or_evicted_frac": fmt_num(et.get("err_unwritten_or_evicted_frac")),
            "err_slot_collision_smear_frac": fmt_num(et.get("err_slot_collision_smear_frac")),
            "err_isolated_readout_miss_frac": fmt_num(et.get("err_isolated_readout_miss_frac")),
            "a_fact_mean": fmt_num(gs.get("a_fact_mean")),
            "a_distractor_mean": fmt_num(gs.get("a_distractor_mean")),
            "a_diff": fmt_num(gs.get("a_diff")),
            "w_kv_mean": fmt_num(gs.get("w_kv_mean")),
            "gamma_rot_mean": fmt_num(gs.get("gamma_rot_mean")),
            "pointer_step_rad_mean": fmt_num(gs.get("pointer_step_rad_mean")),
            "rho_ptr_mean": fmt_num(gs.get("rho_ptr_mean")),
            "kappa_ptr_mean": fmt_num(gs.get("kappa_ptr_mean")),
            "occ_total_mean": fmt_num(gs.get("occ_total_mean")),
            "occ_max_slot_mean": fmt_num(gs.get("occ_max_slot_mean")),
            "c_marshal_mean": fmt_num(gs.get("c_marshal_mean")),
            "kappa_marshal_mean": fmt_num(gs.get("kappa_marshal_mean")),
            "gamma_vip_mean": fmt_num(gs.get("gamma_vip_mean")),
            "b_open_mean": fmt_num(gs.get("b_open_mean")),
            "backpressure_p_mean": fmt_num(gs.get("backpressure_p_mean")),
            "vip_score_fact_mean": fmt_num(gs.get("vip_score_fact_mean")),
            "vip_score_distractor_mean": fmt_num(gs.get("vip_score_distractor_mean")),
            "eta_vip_mean": fmt_num(gs.get("eta_vip_mean")),
            "b_bar_mean": fmt_num(gs.get("b_bar_mean")),
            "bar_sink_share_fact_mean": fmt_num(gs.get("bar_sink_share_fact_mean")),
            "bar_sink_share_distractor_mean": fmt_num(gs.get("bar_sink_share_distractor_mean")),
            "turnover_delta_mean": fmt_num(gs.get("turnover_delta_mean")),
            "kv_to_lie_coupling_rms": fmt_num(gs.get("kv_to_lie_coupling_rms")),
            "rms_lie_out": fmt_num(gs.get("rms_lie_out")),
            "rms_kv_out": fmt_num(gs.get("rms_kv_out")),
            "lie_to_kv_rms_ratio": fmt_num(gs.get("lie_to_kv_rms_ratio")),
            "alpha_kv_mean": fmt_num(gs.get("alpha_kv_mean")),
            "min_eig_lambda": fmt_num(gs.get("min_eig_lambda")),
            "wall_clock_s": fmt_num(wall_clock_s),
            "source_path": source_path,
        }

    for cver, rel_rev, imm_m, final_rev in [
        ("v1.27:0", "public/data/v1_27_single_kernel/stage0_revision_ledger.json", "IMM-v127", "rev_1"),
        ("v1.28:0", "public/data/v1_28_serial_kernel/stage0_revision_ledger.json", "IMM-v128", "rev_1"),
        ("v1.29:0", "public/data/v1_29_marshal_clicker/stage0_revision_ledger.json", "IMM-v129", "rev_2"),
        ("v1.30:0", "public/data/v1_30_bar_marshal/stage0_revision_ledger.json", "IMM-v130", "rev_2"),
        ("v1.31:0", "public/data/v1_31_dualspeed_scaling/stage0_revision_ledger.json", "IMM-DualSpeed", "rev_1"),
        ("v1.32:0", "public/data/v1_32_dualspeed_scaling/stage0_revision_ledger.json", "IMM-DualSpeed", "rev_0"),
        ("v1.33:0", "public/data/v1_33_around_l1_scaling/stage0_revision_ledger.json", "IMM-DualSpeed", "rev_0"),
        ("v1.34:0", "public/data/v1_34_fade_scaling/stage0_revision_ledger.json", "IMM-DualSpeed", "rev_0"),
        ("v1.35:0", "public/data/v1_35_linear_key_scaling/stage0_revision_ledger.json", "IMM-DualSpeed", "rev_0"),
        ("v1.36:0", "public/data/v1_36_dualspeed_2004b_scaling/stage0_revision_ledger.json", "IMM-DualSpeed", "rev_0"),
    ]:
        rev_d = load_json_rel(rel_rev)
        if not isinstance(rev_d, dict):
            continue
        fdec = rev_d.get("funnel_decision", "STAGE0_HARD_STOP")
        for rev_entry in rev_d.get("revisions", []):
            rname = str(rev_entry.get("revision", "NA"))
            if rname == final_rev:
                continue
            rwall = rev_entry.get("rev_gpu_wall_s")
            for pid, ppass in sorted((rev_entry.get("probe_status") or {}).items()):
                rows.append(
                    _base_forensics_row(
                        campaign_version=cver,
                        revision=rname,
                        probe_id=pid,
                        regime="stage0_revision_check",
                        tier="NA",
                        model_variant=imm_m,
                        device_label="NA",
                        gate_passed=ppass,
                        funnel_decision=fdec,
                        primary_failure_mode="NONE" if ppass else f"{rname.upper()}_STAGE0_FAIL",
                        wall_clock_s=rwall,
                        source_path=rel_rev,
                    )
                )

    rel_np = "public/data/v1_27_single_kernel/napkin_probes_1_27.json"
    npd = load_json_rel(rel_np)
    if isinstance(npd, dict):
        fdec = npd.get("funnel_decision", "STAGE0_HARD_STOP")
        dev_main = (npd.get("device") or {}).get("gpu_name", "RTX_5070")
        p1a = npd.get("probe1a_noop_persistence", {})
        p1b = npd.get("probe1b_j2_a1_limit", {})
        p2 = npd.get("probe2_mup_dual_gpu", {})
        p3 = npd.get("probe3_parity_o1_and_32k", {})
        p4 = npd.get("probe4_unified_toys", {})
        p4a = p4.get("probe4a_sparse_two_entity", {})
        p4b = p4.get("probe4b_dense_nonabelian", {})
        p5 = npd.get("probe5_val_only_benchmark", {})
        p5a = p5.get("core_88k", {})
        p5b = p5.get("s_250k_babilong", {})

        rows.extend([
            _base_forensics_row(
                revision="rev_1",
                probe_id="1A",
                regime="noop_persistence_t4096",
                tier="SingleHead",
                model_variant="IMM-v127-Kernel",
                device_label=dev_main,
                gate_passed=p1a.get("passed"),
                funnel_decision=fdec,
                metric_name="leak_max_drift",
                metric_value=p1a.get("leak_max_drift"),
                gate_threshold=0.005,
                primary_failure_mode="NONE",
                wall_clock_s=p1a.get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="1B",
                regime="j2_a1_alpha0_limit_t32",
                tier="SingleHead",
                model_variant="IMM-v127-Kernel",
                device_label=dev_main,
                gate_passed=p1b.get("passed"),
                funnel_decision=fdec,
                metric_name="lam_T_max_fwd_diff",
                metric_value=(p1b.get("fwd_diffs") or {}).get("lam_T", p1b.get("max_fwd_diff")),
                gate_threshold=1e-5,
                primary_failure_mode="LAM_T_FP32_PRECISION_DRIFT",
                wall_clock_s=p1b.get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="2",
                regime="mup_width_invariance_1000init",
                tier="MultiTier_64_384",
                model_variant="IMM-v127",
                device_label=dev_main,
                gate_passed=p2.get("passed"),
                funnel_decision=fdec,
                metric_name="max_width_spread_pct",
                metric_value=max((p2.get("spreads_pct") or {}).values()) if p2.get("spreads_pct") else None,
                gate_threshold=12.0,
                primary_failure_mode="NONE",
                wall_clock_s=p2.get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="3",
                regime="throughput_32k_b1",
                tier="L_4M",
                model_variant="IMM-v127",
                device_label=p3.get("bench_device", "RTX_3060"),
                gate_passed=p3.get("passed"),
                funnel_decision=fdec,
                metric_name="l4m_32k_b1_ms_per_query",
                metric_value=((p3.get("timings_32k") or {}).get("L4M_IMM-v127") or {}).get("B1", {}).get("ms_per_query"),
                gate_threshold=125.0,
                primary_failure_mode="L4M_32K_B1_LATENCY_EXCEEDS_125MS",
                wall_clock_s=p3.get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="4A",
                regime="toy_sparse_2ent_50noise",
                tier="S_250k",
                model_variant="IMM-v127",
                device_label=dev_main,
                gate_passed=p4a.get("passed"),
                funnel_decision=fdec,
                metric_name="best_val_acc",
                metric_value=p4a.get("best_val_acc"),
                gate_threshold=0.95,
                primary_failure_mode="OPEN_INIT_SPARSITY_COLLAPSE",
                wall_clock_s=p4a.get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="4B_s250k",
                regime="toy_dense_s3_8hop",
                tier="S_250k",
                model_variant="IMM-v127",
                device_label=dev_main,
                gate_passed=(p4b.get("s_250k") or {}).get("passed"),
                funnel_decision=fdec,
                metric_name="best_val_acc",
                metric_value=(p4b.get("s_250k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="DENSE_NONABELIAN_COMPOSITION_MISS",
                wall_clock_s=(p4b.get("s_250k") or {}).get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="4B_core88k",
                regime="toy_dense_s3_8hop",
                tier="Core_88k",
                model_variant="IMM-v127-Core",
                device_label=dev_main,
                gate_passed=(p4b.get("core_88k") or {}).get("passed"),
                funnel_decision=fdec,
                metric_name="best_val_acc",
                metric_value=(p4b.get("core_88k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="DENSE_NONABELIAN_COMPOSITION_MISS",
                wall_clock_s=(p4b.get("core_88k") or {}).get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="5a",
                regime="statebench_core_val_only",
                tier="Core_88k",
                model_variant="IMM-v127-Core",
                device_label=p5a.get("device", "RTX_3060"),
                gate_passed=p5a.get("passed"),
                funnel_decision=fdec,
                metric_name="val_composite",
                metric_value=p5a.get("val_composite"),
                gate_threshold=p5a.get("threshold", 0.35),
                primary_failure_mode="LIE_PATHWAY_DOMINANCE_AND_ALPHA_KV_STARVATION",
                slot_health=p5a.get("slot_health"),
                error_tax=p5a.get("error_taxonomy"),
                gate_stats=p5a.get("gate_stats"),
                wall_clock_s=p5a.get("wall_clock_s"),
                source_path=rel_np,
            ),
            _base_forensics_row(
                revision="rev_1",
                probe_id="5b",
                regime="babilong_val_only",
                tier="S_250k",
                model_variant="IMM-v127",
                device_label=p5b.get("device", dev_main),
                gate_passed=p5b.get("passed"),
                funnel_decision=fdec,
                metric_name="val_short_acc",
                metric_value=p5b.get("val_short_acc"),
                gate_threshold=p5b.get("val_short_threshold", 0.485),
                primary_failure_mode="OPEN_GATE_DISTRACTOR_LEAK_SLOT_COLLAPSE_READ_COMPOSITION_MISS",
                slot_health=p5b.get("slot_health"),
                error_tax=p5b.get("error_taxonomy"),
                gate_stats=p5b.get("gate_stats"),
                wall_clock_s=p5b.get("wall_clock_s"),
                source_path=rel_np,
            ),
        ])

    rel_np28 = "public/data/v1_28_serial_kernel/napkin_probes_1_28.json"
    npd28 = load_json_rel(rel_np28)
    if isinstance(npd28, dict):
        fdec28 = npd28.get("funnel_decision", "STAGE0_HARD_STOP")
        p1a28 = npd28.get("probe1a_noop_persistence", {})
        p1b28 = npd28.get("probe1b_j2_a1_limit", {})
        p2_28 = npd28.get("probe2_mup_dual_gpu", {})
        p3_28 = npd28.get("probe3_parity_o1_and_32k", {})
        p4_28 = npd28.get("probe4_unified_toys", {})
        p4a28 = p4_28.get("probe4a_sparse_two_entity", {})
        p4b28 = p4_28.get("probe4b_dense_nonabelian", {})
        p5_28 = npd28.get("probe5_val_only_benchmark", {})
        p5a28 = p5_28.get("core_88k", {})
        p5b28 = p5_28.get("s_250k_babilong", {})
        dev_p2 = ((p2_28.get("dual_gpu_kernel_parity") or {}).get("cuda:0") or {}).get("device", "RTX_5070")

        rows.extend([
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="1A",
                regime="noop_persistence_t4096",
                tier="SingleHead",
                model_variant="IMM-v128-Kernel",
                device_label=dev_p2,
                gate_passed=p1a28.get("passed"),
                funnel_decision=fdec28,
                metric_name="leak_max_drift",
                metric_value=p1a28.get("leak_max_drift"),
                gate_threshold=0.005,
                primary_failure_mode="VMEM_NOOP_LEAK_EXCEEDS_0_005",
                wall_clock_s=p1a28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="1B",
                regime="j2_a1_wkv2lie0_limit_t32",
                tier="SingleHead",
                model_variant="IMM-v128-Kernel",
                device_label=dev_p2,
                gate_passed=p1b28.get("passed"),
                funnel_decision=fdec28,
                metric_name="lamt_rel",
                metric_value=p1b28.get("Lambda_T_rel"),
                gate_threshold=1e-5,
                primary_failure_mode="NONE",
                wall_clock_s=p1b28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="2",
                regime="mup_width_invariance_1000init",
                tier="MultiTier_64_384",
                model_variant="IMM-v128",
                device_label=dev_p2,
                gate_passed=p2_28.get("passed"),
                funnel_decision=fdec28,
                metric_name="max_width_spread_pct",
                metric_value=max((p2_28.get("spreads_pct") or {}).values()) if p2_28.get("spreads_pct") else None,
                gate_threshold=12.0,
                primary_failure_mode="MUP_GRAD_NORM_W_A_SPREAD_EXCEEDS_12PCT",
                wall_clock_s=p2_28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="3",
                regime="throughput_32k_b1",
                tier="L_4M",
                model_variant="IMM-v128",
                device_label=p3_28.get("bench_device", "RTX_3060"),
                gate_passed=p3_28.get("passed"),
                funnel_decision=fdec28,
                metric_name="l4m_32k_b1_ms_per_query",
                metric_value=((p3_28.get("timings_32k") or {}).get("L4M_IMM-v128") or {}).get("B1", {}).get("ms_per_query"),
                gate_threshold=140.0,
                primary_failure_mode="NONE",
                wall_clock_s=p3_28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="4A",
                regime="toy_sparse_2ent_50noise",
                tier="S_250k",
                model_variant="IMM-v128",
                device_label=dev_p2,
                gate_passed=p4a28.get("passed"),
                funnel_decision=fdec28,
                metric_name="best_val_acc",
                metric_value=p4a28.get("best_val_acc"),
                gate_threshold=0.95,
                primary_failure_mode="SPARSE_TWO_ENTITY_A_SEP_NEGATIVE",
                slot_health=p4a28.get("slot_health"),
                wall_clock_s=p4a28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="4B_s250k",
                regime="toy_dense_s3_8hop",
                tier="S_250k",
                model_variant="IMM-v128",
                device_label=dev_p2,
                gate_passed=(p4b28.get("s_250k") or {}).get("passed"),
                funnel_decision=fdec28,
                metric_name="best_val_acc",
                metric_value=(p4b28.get("s_250k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="DENSE_NONABELIAN_COMPOSITION_MISS",
                wall_clock_s=(p4b28.get("s_250k") or {}).get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="4B_core88k",
                regime="toy_dense_s3_8hop",
                tier="Core_88k",
                model_variant="IMM-v128-Core",
                device_label=dev_p2,
                gate_passed=(p4b28.get("core_88k") or {}).get("passed"),
                funnel_decision=fdec28,
                metric_name="best_val_acc",
                metric_value=(p4b28.get("core_88k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="NONE",
                wall_clock_s=(p4b28.get("core_88k") or {}).get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="5a",
                regime="statebench_core_val_only",
                tier="Core_88k",
                model_variant="IMM-v128-Core",
                device_label=p5a28.get("device", "RTX_3060"),
                gate_passed=p5a28.get("passed"),
                funnel_decision=fdec28,
                metric_name="val_composite",
                metric_value=p5a28.get("val_composite"),
                gate_threshold=p5a28.get("threshold", 0.35),
                primary_failure_mode="CORE_GATE_A_SATURATION_ZERO_DIFF",
                slot_health=p5a28.get("slot_health"),
                error_tax=p5a28.get("error_taxonomy"),
                gate_stats=p5a28.get("gate_stats"),
                wall_clock_s=p5a28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
            _base_forensics_row(
                campaign_version="v1.28:0",
                revision="rev_1",
                probe_id="5b",
                regime="babilong_val_only",
                tier="S_250k",
                model_variant="IMM-v128",
                device_label=p5b28.get("device", dev_p2),
                gate_passed=p5b28.get("passed"),
                funnel_decision=fdec28,
                metric_name="dead_slots_frac",
                metric_value=p5b28.get("dead_slots_frac"),
                gate_threshold=p5b28.get("dead_slots_frac_max", 0.125),
                primary_failure_mode="SLOT_COLLISION_SMEAR_AND_DEAD_SLOTS_EXCEED_0_125",
                slot_health=p5b28.get("slot_health"),
                error_tax=p5b28.get("error_taxonomy"),
                gate_stats=p5b28.get("gate_stats"),
                wall_clock_s=p5b28.get("wall_clock_s"),
                source_path=rel_np28,
            ),
        ])

    rel_np29 = "public/data/v1_29_marshal_clicker/napkin_probes_1_29.json"
    npd29 = load_json_rel(rel_np29)
    if isinstance(npd29, dict):
        fdec29 = npd29.get("funnel_decision", "STAGE0_HARD_STOP")
        p1a29 = npd29.get("probe1a_noop_persistence", {})
        p1b29 = npd29.get("probe1b_j2_a1_limit", {})
        p2_29 = npd29.get("probe2_mup_dual_gpu", {})
        p3_29 = npd29.get("probe3_parity_o1_and_32k", {})
        p4_29 = npd29.get("probe4_unified_toys", {})
        p4a29 = p4_29.get("probe4a_sparse_two_entity", {})
        p4b29 = p4_29.get("probe4b_dense_nonabelian", {})
        p5_29 = npd29.get("probe5_val_only_benchmark", {})
        p5a29 = p5_29.get("core_88k", {})
        p5b29 = p5_29.get("s_250k_babilong", {})
        dev_p2_29 = ((p2_29.get("dual_gpu_kernel_parity") or {}).get("cuda:0") or {}).get("device", "RTX_5070")

        rows.extend([
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="1A",
                regime="noop_persistence_t4096",
                tier="SingleHead",
                model_variant="IMM-v129-Kernel",
                device_label=dev_p2_29,
                gate_passed=p1a29.get("passed"),
                funnel_decision=fdec29,
                metric_name="leak_max_drift",
                metric_value=p1a29.get("leak_max_drift"),
                gate_threshold=0.005,
                primary_failure_mode="NONE",
                wall_clock_s=p1a29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="1B",
                regime="j2_a1_wkv2lie0_limit_t32",
                tier="SingleHead",
                model_variant="IMM-v129-Kernel",
                device_label=dev_p2_29,
                gate_passed=p1b29.get("passed"),
                funnel_decision=fdec29,
                metric_name="lamt_rel",
                metric_value=p1b29.get("Lambda_T_rel"),
                gate_threshold=1e-5,
                primary_failure_mode="NONE",
                wall_clock_s=p1b29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="2",
                regime="mup_width_invariance_1000init",
                tier="MultiTier_64_384",
                model_variant="IMM-v129",
                device_label=dev_p2_29,
                gate_passed=p2_29.get("passed"),
                funnel_decision=fdec29,
                metric_name="max_width_spread_pct",
                metric_value=max((p2_29.get("spreads_pct") or {}).values()) if p2_29.get("spreads_pct") else None,
                gate_threshold=12.0,
                primary_failure_mode="MUP_GRAD_NORM_W_A_SPREAD_EXCEEDS_12PCT",
                wall_clock_s=p2_29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="3",
                regime="throughput_32k_b1",
                tier="L_4M",
                model_variant="IMM-v129",
                device_label=p3_29.get("bench_device", "RTX_3060"),
                gate_passed=p3_29.get("passed"),
                funnel_decision=fdec29,
                metric_name="l4m_32k_b1_ms_per_query",
                metric_value=((p3_29.get("timings_32k") or {}).get("L4M_IMM-v129") or {}).get("B1", {}).get("ms_per_query"),
                gate_threshold=145.0,
                primary_failure_mode="L4M_32K_B1_LATENCY_EXCEEDS_145MS",
                wall_clock_s=p3_29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="4A",
                regime="toy_sparse_2ent_50noise",
                tier="S_250k",
                model_variant="IMM-v129",
                device_label=dev_p2_29,
                gate_passed=p4a29.get("passed"),
                funnel_decision=fdec29,
                metric_name="best_val_acc",
                metric_value=p4a29.get("best_val_acc"),
                gate_threshold=0.95,
                primary_failure_mode="SPARSE_TWO_ENTITY_A_SEP_NEGATIVE",
                slot_health=p4a29.get("slot_health"),
                wall_clock_s=p4a29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="4B_s250k",
                regime="toy_dense_s3_8hop",
                tier="S_250k",
                model_variant="IMM-v129",
                device_label=dev_p2_29,
                gate_passed=(p4b29.get("s_250k") or {}).get("passed"),
                funnel_decision=fdec29,
                metric_name="best_val_acc",
                metric_value=(p4b29.get("s_250k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="NONE",
                wall_clock_s=(p4b29.get("s_250k") or {}).get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="4B_core88k",
                regime="toy_dense_s3_8hop",
                tier="Core_88k",
                model_variant="IMM-v129-Core",
                device_label=dev_p2_29,
                gate_passed=(p4b29.get("core_88k") or {}).get("passed"),
                funnel_decision=fdec29,
                metric_name="best_val_acc",
                metric_value=(p4b29.get("core_88k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="NONE",
                wall_clock_s=(p4b29.get("core_88k") or {}).get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="5a",
                regime="statebench_core_val_only",
                tier="Core_88k",
                model_variant="IMM-v129-Core",
                device_label=p5a29.get("device", "RTX_3060"),
                gate_passed=p5a29.get("passed"),
                funnel_decision=fdec29,
                metric_name="val_composite",
                metric_value=p5a29.get("val_composite"),
                gate_threshold=p5a29.get("threshold", 0.35),
                primary_failure_mode="CORE_BACKPRESSURE_WEAK_AND_A_DIFF_NEGATIVE",
                slot_health=p5a29.get("slot_health"),
                error_tax=p5a29.get("error_taxonomy"),
                gate_stats=p5a29.get("gate_stats"),
                wall_clock_s=p5a29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
            _base_forensics_row(
                campaign_version="v1.29:0",
                revision="rev_2",
                probe_id="5b",
                regime="babilong_val_only",
                tier="S_250k",
                model_variant="IMM-v129",
                device_label=p5b29.get("device", dev_p2_29),
                gate_passed=p5b29.get("passed"),
                funnel_decision=fdec29,
                metric_name="mean_a_distractor",
                metric_value=p5b29.get("mean_a_distractor"),
                gate_threshold=p5b29.get("mean_a_distractor_max", 0.20),
                primary_failure_mode="DOOR_BACKPRESSURE_TOO_WEAK_A_DIST_0_5915_SLOT_SMEAR_0_9765",
                slot_health=p5b29.get("slot_health"),
                error_tax=p5b29.get("error_taxonomy"),
                gate_stats=p5b29.get("gate_stats"),
                wall_clock_s=p5b29.get("wall_clock_s"),
                source_path=rel_np29,
            ),
        ])

    rel_np30 = "public/data/v1_30_bar_marshal/napkin_probes_1_30.json"
    npd30 = load_json_rel(rel_np30)
    if isinstance(npd30, dict):
        fdec30 = npd30.get("funnel_decision", "STAGE0_HARD_STOP")
        p1a30 = npd30.get("probe1a_noop_persistence", {})
        p1b30 = npd30.get("probe1b_j2_a1_limit", {})
        p2_30 = npd30.get("probe2_mup_dual_gpu", {})
        p3_30 = npd30.get("probe3_parity_o1_and_32k", {})
        p4_30 = npd30.get("probe4_unified_toys", {})
        p4a30 = p4_30.get("probe4a_sparse_two_entity", {})
        p4b30 = p4_30.get("probe4b_dense_nonabelian", {})
        p5_30 = npd30.get("probe5_val_only_benchmark", {})
        p5a30 = p5_30.get("core_88k", {})
        p5b30 = p5_30.get("s_250k_babilong", {})
        dev_p2_30 = ((p2_30.get("dual_gpu_kernel_parity") or {}).get("cuda:0") or {}).get("device", "RTX_5070")

        rows.extend([
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="1A",
                regime="noop_persistence_t4096",
                tier="SingleHead",
                model_variant="IMM-v130-Kernel",
                device_label=dev_p2_30,
                gate_passed=p1a30.get("passed"),
                funnel_decision=fdec30,
                metric_name="leak_max_drift",
                metric_value=p1a30.get("leak_max_drift"),
                gate_threshold=0.005,
                primary_failure_mode="NONE",
                wall_clock_s=p1a30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="1B",
                regime="j2_a1_wkv2lie0_limit_t32",
                tier="SingleHead",
                model_variant="IMM-v130-Kernel",
                device_label=dev_p2_30,
                gate_passed=p1b30.get("passed"),
                funnel_decision=fdec30,
                metric_name="lamt_rel",
                metric_value=p1b30.get("Lambda_T_rel"),
                gate_threshold=1e-5,
                primary_failure_mode="NONE",
                wall_clock_s=p1b30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="2",
                regime="mup_width_invariance_1000init",
                tier="MultiTier_64_384",
                model_variant="IMM-v130",
                device_label=dev_p2_30,
                gate_passed=p2_30.get("passed"),
                funnel_decision=fdec30,
                metric_name="max_width_spread_pct",
                metric_value=max((p2_30.get("spreads_pct") or {}).values()) if p2_30.get("spreads_pct") else None,
                gate_threshold=12.0,
                primary_failure_mode="MUP_GRAD_NORM_W_A_SPREAD_EXCEEDS_12PCT",
                wall_clock_s=p2_30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="3",
                regime="throughput_32k_b1",
                tier="L_4M",
                model_variant="IMM-v130",
                device_label=p3_30.get("bench_device_rtx3060", "RTX_3060"),
                gate_passed=p3_30.get("passed"),
                funnel_decision=fdec30,
                metric_name="l4m_32k_b1_ms_per_query",
                metric_value=(p3_30.get("rtx3060_l4m_32k") or {}).get("B1", {}).get("ms_per_query"),
                gate_threshold=145.0,
                primary_failure_mode="NONE",
                wall_clock_s=p3_30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="4A",
                regime="toy_sparse_2ent_50noise",
                tier="S_250k",
                model_variant="IMM-v130",
                device_label=dev_p2_30,
                gate_passed=p4a30.get("passed"),
                funnel_decision=fdec30,
                metric_name="best_val_acc",
                metric_value=p4a30.get("best_val_acc"),
                gate_threshold=0.95,
                primary_failure_mode="SPARSE_TWO_ENTITY_A_SEP_0_0926_MISSES_0_95",
                slot_health=p4a30.get("slot_health"),
                gate_stats={
                    "vip_score_fact_mean": p4a30.get("vip_score_fact_mean"),
                    "vip_score_distractor_mean": p4a30.get("vip_score_distractor_mean"),
                    "bar_sink_share_fact_mean": p4a30.get("bar_sink_share_fact_mean"),
                    "bar_sink_share_distractor_mean": p4a30.get("bar_sink_share_distractor_mean"),
                },
                wall_clock_s=p4a30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="4B_s250k",
                regime="toy_dense_s3_8hop",
                tier="S_250k",
                model_variant="IMM-v130",
                device_label=dev_p2_30,
                gate_passed=(p4b30.get("s_250k") or {}).get("passed"),
                funnel_decision=fdec30,
                metric_name="best_val_acc",
                metric_value=(p4b30.get("s_250k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="DENSE_NONABELIAN_S250K_UNDER_0_80",
                wall_clock_s=(p4b30.get("s_250k") or {}).get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="4B_core88k",
                regime="toy_dense_s3_8hop",
                tier="Core_88k",
                model_variant="IMM-v130-Core",
                device_label=dev_p2_30,
                gate_passed=(p4b30.get("core_88k") or {}).get("passed"),
                funnel_decision=fdec30,
                metric_name="best_val_acc",
                metric_value=(p4b30.get("core_88k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="NONE",
                wall_clock_s=(p4b30.get("core_88k") or {}).get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="5a",
                regime="statebench_core_val_only",
                tier="Core_88k",
                model_variant="IMM-v130-Core",
                device_label=p5a30.get("device", dev_p2_30),
                gate_passed=p5a30.get("passed"),
                funnel_decision=fdec30,
                metric_name="val_composite",
                metric_value=p5a30.get("val_composite"),
                gate_threshold=p5a30.get("threshold", 0.35),
                primary_failure_mode="CORE_GATE_INVERSION_AND_WEAK_KV2LIE_COUPLING",
                slot_health=p5a30.get("slot_health"),
                error_tax=p5a30.get("error_taxonomy"),
                gate_stats=p5a30.get("gate_stats"),
                wall_clock_s=p5a30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
            _base_forensics_row(
                campaign_version="v1.30:0",
                revision="rev_2",
                probe_id="5b",
                regime="babilong_val_only",
                tier="S_250k",
                model_variant="IMM-v130",
                device_label=p5b30.get("device", dev_p2_30),
                gate_passed=p5b30.get("passed"),
                funnel_decision=fdec30,
                metric_name="mean_a_distractor",
                metric_value=p5b30.get("mean_a_distractor"),
                gate_threshold=p5b30.get("mean_a_distractor_max", 0.20),
                primary_failure_mode="BACKPRESSURE_COLLAPSE_0_0748_A_DIST_0_5260_SLOT_SMEAR_0_9586",
                slot_health=p5b30.get("slot_health"),
                error_tax=p5b30.get("error_taxonomy"),
                gate_stats=p5b30.get("gate_stats"),
                wall_clock_s=p5b30.get("wall_clock_s"),
                source_path=rel_np30,
            ),
        ])

    for (
        cver_f,
        rev_f,
        rel_np_f,
        m_kern_f,
        fm_4a,
        fm_4b_s250,
        fm_5b_ds,
        mname_5b_std,
        mval_5b_std_k,
        mthr_5b_std_k,
        mthr_5b_std_def,
        fm_5b_std,
    ) in [
        (
            "v1.31:0",
            "rev_1",
            "public/data/v1_31_dualspeed_scaling/napkin_probes_1_31.json",
            "IMM-v131-Kernel",
            "SPARSE_TWO_ENTITY_A_SEP_L1_0_1395_MISSES_0_95",
            "DENSE_NONABELIAN_S250K_UNDER_0_80",
            "L1_GATE_STARVATION_A_DIFF_L1_0_0851_SMEAR_0_7049",
            "val_short_acc",
            "val_short_acc",
            "val_short_threshold",
            0.485,
            "STANDARD_VAL_SHORT_0_4667_A_DIFF_L1_0_1405_SMEAR_0_5875",
        ),
        (
            "v1.32:0",
            "rev_0",
            "public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json",
            "IMM-v132-Kernel",
            "SPARSE_TWO_ENTITY_A_SEP_L1_NEG_0_3275_MISSES_0_95",
            "NONE",
            "L1_GATE_SATURATION_A_DIST_L1_0_9863_A_DIFF_L1_NEG_0_0453_SMEAR_0_9589",
            "a_diff_L1",
            "a_diff_L1",
            "a_diff_L1_min",
            0.18,
            "STANDARD_L1_SATURATION_A_DIST_L1_0_9749_A_DIFF_L1_NEG_0_0624_SMEAR_0_8779",
        ),
        (
            "v1.33:0",
            "rev_0",
            "public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json",
            "IMM-v133-Kernel",
            "SPARSE_TWO_ENTITY_A_SEP_L1_0_0242_MISSES_0_95",
            "DENSE_NONABELIAN_S250K_UNDER_0_80",
            "L1_STARVATION_A_FACT_L1_0_1086_A_DIFF_L1_0_0979_SMEAR_0_9460",
            "a_diff_L1",
            "a_diff_L1",
            "a_diff_L1_min",
            0.18,
            "STANDARD_L1_STARVATION_A_FACT_L1_0_0270_A_DIFF_L1_0_0238_SMEAR_0_8200",
        ),
        (
            "v1.34:0",
            "rev_0",
            "public/data/v1_34_fade_scaling/napkin_probes_1_34.json",
            "IMM-v134-Kernel",
            "SPARSE_TWO_ENTITY_A_SEP_L1_0_2695_MISSES_0_95",
            "NONE",
            "NONE",
            "a_fact_L1",
            "a_fact_L1",
            "a_fact_L1_min",
            0.25,
            "STANDARD_A_FACT_L1_0_2394_ERR_UNWRITTEN_0_5152",
        ),
        (
            "v1.35:0",
            "rev_0",
            "public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json",
            "IMM-v135-Kernel",
            "SPARSE_TWO_ENTITY_A_SEP_L1_0_3157_MISSES_0_95",
            "NONE",
            "CORPUS_DEAD_SLOTS_0_1875_GT_0_125_ERR_SMEAR_0_9295",
            "a_diff_L1",
            "a_diff_L1",
            "a_diff_L1_min",
            0.18,
            "NONE",
        ),
        (
            "v1.36:0",
            "rev_0",
            "public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json",
            "IMM-v136-Kernel",
            "NONE",
            "NONE",
            "CORPUS_DEAD_SLOTS_0_15625_GT_0_125_ERR_SMEAR_0_9395",
            "a_diff_L1",
            "a_diff_L1",
            "a_diff_L1_min",
            0.18,
            "NONE",
        ),
    ]:
        npd_f = load_json_rel(rel_np_f)
        if not isinstance(npd_f, dict):
            continue
        fdec_f = npd_f.get("funnel_decision", "STAGE0_HARD_STOP")
        p1a_f = npd_f.get("probe1a_noop_persistence", {})
        p1b_f = npd_f.get("probe1b_j2_a1_limit", {})
        p2_f = npd_f.get("probe2_mup_dual_gpu", {})
        p3_f = npd_f.get("probe3_parity_o1_and_32k", {})
        p4_f = npd_f.get("probe4_unified_toys", {})
        p4a_f = p4_f.get("probe4a_sparse_two_entity", {})
        p4b_f = p4_f.get("probe4b_dense_nonabelian", {})
        p5_f = npd_f.get("probe5_val_only_benchmark", {})
        p5a_f = p5_f.get("core_88k", {})
        p5a_ds_f = p5a_f.get("dualspeed", {})
        p5a_std_f = p5a_f.get("standard", {})
        p5b_f = p5_f.get("s_250k_babilong", {})
        p5b_ds_f = p5b_f.get("dualspeed", {})
        p5b_std_f = p5b_f.get("standard", {})
        dev_p2_f = ((p2_f.get("dual_gpu_kernel_parity") or {}).get("cuda:0") or {}).get("device", "RTX_5070")
        ds_w_sp = (p2_f.get("dualspeed_width") or {}).get("spreads_pct") or {}
        std_w_sp = (p2_f.get("standard_width") or {}).get("spreads_pct") or {}

        rows.extend([
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="1A",
                regime="noop_persistence_t4096",
                tier="SingleHead",
                model_variant=m_kern_f,
                device_label=dev_p2_f,
                gate_passed=p1a_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="leak_max_drift",
                metric_value=p1a_f.get("leak_max_drift"),
                gate_threshold=0.005,
                primary_failure_mode="NONE",
                wall_clock_s=p1a_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="1B",
                regime="j2_a1_wkv2lie0_limit_t32",
                tier="SingleHead",
                model_variant=m_kern_f,
                device_label=dev_p2_f,
                gate_passed=p1b_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="lamt_rel",
                metric_value=p1b_f.get("Lambda_T_rel"),
                gate_threshold=1e-5,
                primary_failure_mode="NONE",
                wall_clock_s=p1b_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="2",
                regime="mup_width_invariance_1000init",
                tier="MultiTier_64_384",
                model_variant="IMM-DualSpeed",
                device_label=dev_p2_f,
                gate_passed=(p2_f.get("dualspeed_width") or {}).get("passed", p2_f.get("passed")),
                funnel_decision=fdec_f,
                metric_name="max_width_spread_pct",
                metric_value=max(ds_w_sp.values()) if ds_w_sp else None,
                gate_threshold=12.0 if cver_f in ("v1.33:0", "v1.34:0", "v1.35:0", "v1.36:0") else 10.0,
                primary_failure_mode=(
                    "MUP_L1_MEAN_ABS_Z_PATRON_16_35PCT_GE_12"
                    if (cver_f == "v1.33:0" and not (p2_f.get("dualspeed_width") or {}).get("passed", True))
                    else (
                        "MUP_XL10M_INIT_A0_GAP_0_0457_LT_0_05"
                        if (cver_f == "v1.35:0" and not (p2_f.get("dualspeed_width") or {}).get("passed", True))
                        else "NONE"
                    )
                ),
                wall_clock_s=p2_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="2",
                regime="mup_width_invariance_1000init",
                tier="MultiTier_64_384",
                model_variant="IMM-Standard",
                device_label=dev_p2_f,
                gate_passed=(p2_f.get("standard_width") or {}).get("passed", p2_f.get("passed")),
                funnel_decision=fdec_f,
                metric_name="max_width_spread_pct",
                metric_value=max(std_w_sp.values()) if std_w_sp else None,
                gate_threshold=12.0 if cver_f in ("v1.33:0", "v1.34:0", "v1.35:0", "v1.36:0") else 10.0,
                primary_failure_mode=(
                    "MUP_L1_GRAD_NORM_W_A_12_12PCT_GE_12"
                    if (cver_f == "v1.33:0" and not (p2_f.get("standard_width") or {}).get("passed", True))
                    else "NONE"
                ),
                wall_clock_s=p2_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="3",
                regime="throughput_32k_b1",
                tier="L_4M",
                model_variant="IMM-DualSpeed",
                device_label=p3_f.get("bench_device_rtx3060", "RTX_3060"),
                gate_passed=p3_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="l4m_32k_b1_ms_per_query",
                metric_value=(p3_f.get("rtx3060_l4m_32k") or {}).get("B1", {}).get("ms_per_query"),
                gate_threshold=155.0 if cver_f in ("v1.35:0", "v1.36:0") else 145.0,
                primary_failure_mode="NONE",
                wall_clock_s=p3_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="4A",
                regime="toy_sparse_2ent_50noise",
                tier="S_250k",
                model_variant="IMM-DualSpeed",
                device_label=dev_p2_f,
                gate_passed=p4a_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="best_val_acc",
                metric_value=p4a_f.get("best_val_acc"),
                gate_threshold=0.95,
                primary_failure_mode=fm_4a,
                slot_health=p4a_f.get("slot_health"),
                gate_stats={
                    "vip_score_fact_mean": p4a_f.get("vip_score_fact_L1"),
                    "vip_score_distractor_mean": p4a_f.get("vip_score_distractor_L1"),
                    "bar_sink_share_fact_mean": p4a_f.get("bar_sink_share_fact_L1"),
                    "bar_sink_share_distractor_mean": p4a_f.get("bar_sink_share_distractor_L1"),
                },
                wall_clock_s=p4a_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="4B_s250k",
                regime="toy_dense_s3_8hop",
                tier="S_250k",
                model_variant="IMM-DualSpeed",
                device_label=dev_p2_f,
                gate_passed=(p4b_f.get("s_250k") or {}).get("passed"),
                funnel_decision=fdec_f,
                metric_name="best_val_acc",
                metric_value=(p4b_f.get("s_250k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode=fm_4b_s250,
                wall_clock_s=(p4b_f.get("s_250k") or {}).get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="4B_core88k",
                regime="toy_dense_s3_8hop",
                tier="Core_88k",
                model_variant="IMM-DualSpeed-Core",
                device_label=dev_p2_f,
                gate_passed=(p4b_f.get("core_88k") or {}).get("passed"),
                funnel_decision=fdec_f,
                metric_name="best_val_acc",
                metric_value=(p4b_f.get("core_88k") or {}).get("best_val_acc"),
                gate_threshold=0.80,
                primary_failure_mode="DENSE_NONABELIAN_CORE88K_UNDER_0_80",
                wall_clock_s=(p4b_f.get("core_88k") or {}).get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="5a",
                regime="statebench_core_val_only",
                tier="Core_88k",
                model_variant="IMM-DualSpeed-Core",
                device_label=p5a_ds_f.get("device", dev_p2_f),
                gate_passed=p5a_ds_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="val_composite",
                metric_value=p5a_ds_f.get("val_composite"),
                gate_threshold=p5a_ds_f.get("threshold", 0.345),
                primary_failure_mode="CORE_TIMESCALE_ABLATION_UNDER_0_345",
                slot_health=p5a_ds_f.get("slot_health"),
                error_tax=p5a_ds_f.get("error_taxonomy"),
                gate_stats=p5a_ds_f.get("gate_stats"),
                wall_clock_s=p5a_ds_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="5a",
                regime="statebench_core_val_only",
                tier="Core_88k",
                model_variant="IMM-Standard-Core",
                device_label=p5a_std_f.get("device", dev_p2_f),
                gate_passed=p5a_std_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="val_composite",
                metric_value=p5a_std_f.get("val_composite"),
                gate_threshold=p5a_std_f.get("threshold", 0.345),
                primary_failure_mode="CORE_STANDARD_UNDER_0_345",
                slot_health=p5a_std_f.get("slot_health"),
                error_tax=p5a_std_f.get("error_taxonomy"),
                gate_stats=p5a_std_f.get("gate_stats"),
                wall_clock_s=p5a_std_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="5b",
                regime="babilong_val_only",
                tier="S_250k",
                model_variant="IMM-DualSpeed",
                device_label=p5b_ds_f.get("device", dev_p2_f),
                gate_passed=p5b_ds_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name="corpus_dead_slots_frac" if cver_f in ("v1.35:0", "v1.36:0") else "a_diff_L1",
                metric_value=p5b_ds_f.get("corpus_dead_slots_frac" if cver_f in ("v1.35:0", "v1.36:0") else "a_diff_L1"),
                gate_threshold=(
                    p5b_ds_f.get("corpus_dead_slots_frac_max", 0.125)
                    if cver_f in ("v1.35:0", "v1.36:0")
                    else p5b_ds_f.get("a_diff_L1_min", 0.25 if cver_f == "v1.31:0" else 0.18)
                ),
                primary_failure_mode=fm_5b_ds,
                slot_health=p5b_ds_f.get("slot_health"),
                error_tax=p5b_ds_f.get("error_taxonomy"),
                gate_stats=p5b_ds_f.get("gate_stats"),
                wall_clock_s=p5b_ds_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
            _base_forensics_row(
                campaign_version=cver_f,
                revision=rev_f,
                probe_id="5b",
                regime="babilong_val_only",
                tier="S_250k",
                model_variant="IMM-Standard",
                device_label=p5b_std_f.get("device", dev_p2_f),
                gate_passed=p5b_std_f.get("passed"),
                funnel_decision=fdec_f,
                metric_name=mname_5b_std,
                metric_value=p5b_std_f.get(mval_5b_std_k),
                gate_threshold=p5b_std_f.get(mthr_5b_std_k, mthr_5b_std_def),
                primary_failure_mode=fm_5b_std,
                slot_health=p5b_std_f.get("slot_health"),
                error_tax=p5b_std_f.get("error_taxonomy"),
                gate_stats=p5b_std_f.get("gate_stats"),
                wall_clock_s=p5b_std_f.get("wall_clock_s"),
                source_path=rel_np_f,
            ),
        ])

    rel_v32_f = "public/data/verify_v1_32_0_stage0.json"
    dv32_f = load_json_rel(rel_v32_f)
    if isinstance(dv32_f, dict):
        fdec32_v = dv32_f.get("funnel_decision", "STAGE0_HARD_STOP")
        c3_v32 = dv32_f.get("C3_live_dual_gpu_and_mup") or {}
        dev_c0_32 = ((c3_v32.get("gpus") or {}).get("cuda:0") or {}).get("device", "RTX_5070")
        mup_live_32 = c3_v32.get("live_per_role_mup_spotcheck") or {}
        for arm_mup, fm_mup in [
            ("IMM-DualSpeed", "C3_LIVE_PER_ROLE_MUP_L1_SPREAD_15_26PCT_GE_12"),
            ("IMM-Standard", "NONE"),
        ]:
            am_d = mup_live_32.get(arm_mup)
            if isinstance(am_d, dict):
                l1_spread = (am_d.get("spreads_pct") or {}).get("L1_mean_abs_z_patron_spread_pct")
                passed_c3 = (l1_spread is not None and float(l1_spread) < 12.0 and float(am_d.get("max_spread_pct", 0.0)) < 12.0)
                rows.append(
                    _base_forensics_row(
                        campaign_version="v1.32:0",
                        revision="rev_0",
                        probe_id="C3_mup_live",
                        regime="c3_live_per_role_mup_spotcheck",
                        tier="MultiTier_64_384",
                        model_variant=arm_mup,
                        device_label=dev_c0_32,
                        gate_passed=passed_c3,
                        funnel_decision=fdec32_v,
                        metric_name="L1_mean_abs_z_patron_spread_pct",
                        metric_value=l1_spread,
                        gate_threshold=12.0,
                        primary_failure_mode=fm_mup,
                        source_path=rel_v32_f,
                    )
                )

    rel_v33_f = "public/data/verify_v1_33_0_stage0.json"
    dv33_f = load_json_rel(rel_v33_f)
    if isinstance(dv33_f, dict):
        fdec33_v = dv33_f.get("funnel_decision", "STAGE0_HARD_STOP")
        c3_v33 = dv33_f.get("C3_live_dual_gpu_and_mup") or {}
        dev_c0_33 = ((c3_v33.get("gpus") or {}).get("cuda:0") or {}).get("device", "RTX_5070")
        mup_live_33 = (c3_v33.get("live_per_role_mup_v133") or {}).get("arms") or {}
        for arm_mup, mname_33, mkey_33, fm_mup in [
            ("IMM-DualSpeed", "L1_mean_abs_z_patron_spread_pct", "L1_mean_abs_z_patron_spread_pct", "C3_LIVE_PER_ROLE_MUP_L1_SPREAD_16_35PCT_GE_12"),
            ("IMM-Standard", "L1_grad_norm_w_a_spread_pct", "L1_grad_norm_w_a_spread_pct", "C3_LIVE_PER_ROLE_MUP_STANDARD_L1_GRAD_12_12PCT_GE_12"),
        ]:
            am_d = mup_live_33.get(arm_mup)
            if isinstance(am_d, dict):
                mval_33 = (am_d.get("spreads_pct") or {}).get(mkey_33)
                passed_c3 = bool(am_d.get("passed"))
                rows.append(
                    _base_forensics_row(
                        campaign_version="v1.33:0",
                        revision="rev_0",
                        probe_id="C3_mup_live",
                        regime="c3_live_per_role_mup_v133",
                        tier="MultiTier_64_384",
                        model_variant=arm_mup,
                        device_label=dev_c0_33,
                        gate_passed=passed_c3,
                        funnel_decision=fdec33_v,
                        metric_name=mname_33,
                        metric_value=mval_33,
                        gate_threshold=12.0,
                        primary_failure_mode="NONE" if passed_c3 else fm_mup,
                        source_path=rel_v33_f,
                    )
                )

    rel_v35_f = "public/data/verify_v1_35_0_stage0.json"
    dv35_f = load_json_rel(rel_v35_f)
    if isinstance(dv35_f, dict):
        fdec35_v = dv35_f.get("funnel_decision", "STAGE0_HARD_STOP")
        c3_v35 = dv35_f.get("live_dual_gpu_and_c3_mup") or {}
        dev_c0_35 = ((c3_v35.get("gpus") or {}).get("cuda:0") or {}).get("device", "RTX_5070")
        mup_live_35 = (c3_v35.get("live_per_role_mup_v135") or {}).get("arms") or {}
        for arm_mup in ("IMM-DualSpeed", "IMM-Standard"):
            am_d = mup_live_35.get(arm_mup)
            if isinstance(am_d, dict):
                passed_c3 = bool(am_d.get("passed"))
                if arm_mup == "IMM-DualSpeed" and not passed_c3:
                    mname_35 = "XL_10M_init_a_0_L0_minus_L1"
                    mval_35 = ((am_d.get("by_tier") or {}).get("XL_10M") or {}).get("init_a_0_L0_minus_L1")
                    gthr_35 = 0.05
                    fm_35 = "C3_LIVE_PER_ROLE_MUP_XL10M_INIT_A0_GAP_0_0457_LT_0_05"
                else:
                    mname_35 = "max_spread_pct"
                    mval_35 = am_d.get("max_spread_pct")
                    gthr_35 = 12.0
                    fm_35 = "NONE" if passed_c3 else "C3_LIVE_PER_ROLE_MUP_FAIL"
                rows.append(
                    _base_forensics_row(
                        campaign_version="v1.35:0",
                        revision="rev_0",
                        probe_id="C3_mup_live",
                        regime="c3_live_per_role_mup_v135",
                        tier="MultiTier_64_384",
                        model_variant=arm_mup,
                        device_label=dev_c0_35,
                        gate_passed=passed_c3,
                        funnel_decision=fdec35_v,
                        metric_name=mname_35,
                        metric_value=mval_35,
                        gate_threshold=gthr_35,
                        primary_failure_mode=fm_35,
                        source_path=rel_v35_f,
                    )
                )

    rel_v36_f = "public/data/verify_v1_36_0_stage0.json"
    dv36_f = load_json_rel(rel_v36_f)
    if isinstance(dv36_f, dict):
        fdec36_v = dv36_f.get("funnel_decision", "STAGE0_HARD_STOP")
        c3_v36 = dv36_f.get("live_dual_gpu_and_c3_mup") or {}
        dev_c0_36 = ((c3_v36.get("gpus") or {}).get("cuda:0") or {}).get("device", "RTX_5070")
        mup_live_36 = (c3_v36.get("live_per_role_mup_v136") or {}).get("arms") or {}
        for arm_mup in ("IMM-DualSpeed", "IMM-Standard"):
            am_d = mup_live_36.get(arm_mup)
            if isinstance(am_d, dict):
                passed_c3 = bool(am_d.get("passed"))
                rows.append(
                    _base_forensics_row(
                        campaign_version="v1.36:0",
                        revision="rev_0",
                        probe_id="C3_mup_live",
                        regime="c3_live_per_role_mup_v136",
                        tier="MultiTier_64_384",
                        model_variant=arm_mup,
                        device_label=dev_c0_36,
                        gate_passed=passed_c3,
                        funnel_decision=fdec36_v,
                        metric_name="max_spread_pct",
                        metric_value=am_d.get("max_spread_pct"),
                        gate_threshold=12.0,
                        primary_failure_mode="NONE" if passed_c3 else "C3_LIVE_PER_ROLE_MUP_FAIL",
                        source_path=rel_v36_f,
                    )
                )

    rows.sort(key=lambda r: (r["campaign_version"], r["revision"], r["probe_id"], r["tier"], r["model_variant"]))
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r[c] for c in columns})


def validate_csv(path: Path, expected_cols: list[str], numeric_cols: set[str], bool_cols: set[str]) -> int:
    """Validate uniform column counts, cell types, snake_case headers, and zero leaked paths."""
    text = path.read_text(encoding="utf-8")
    low = text.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"Sanitization failure in {path.name}: found forbidden substring '{bad}'")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != expected_cols:
            raise ValueError(f"Header mismatch in {path.name}: {header} != {expected_cols}")
        for col in header:
            if not re.match(r"^[a-z][a-z0-9_]*$", col):
                raise ValueError(f"Non-snake_case header '{col}' in {path.name}")

        n_rows = 0
        for row_idx, row in enumerate(reader, start=2):
            if len(row) != len(expected_cols):
                raise ValueError(f"{path.name}:{row_idx} column count {len(row)} != {len(expected_cols)}")
            for col, val in zip(header, row):
                if val == "":
                    raise ValueError(f"{path.name}:{row_idx} col {col} is empty string; expected 'NA'")
                if "±" in val or val.startswith("{") or val.startswith("["):
                    raise ValueError(f"{path.name}:{row_idx} col {col} contains invalid formatting: {val}")
                if col in bool_cols and val not in ("TRUE", "FALSE", "NA"):
                    raise ValueError(f"{path.name}:{row_idx} col {col} invalid bool: {val}")
                if col in numeric_cols and val != "NA":
                    try:
                        x = float(val)
                    except ValueError as exc:
                        raise ValueError(f"{path.name}:{row_idx} col {col} non-numeric '{val}'") from exc
                    if not math.isfinite(x):
                        raise ValueError(f"{path.name}:{row_idx} col {col} non-finite '{val}'")
                if col == "source_path" and (val.startswith("/") or ".worktrees" in val):
                    raise ValueError(f"{path.name}:{row_idx} source_path not canonical repo-relative: {val}")
            n_rows += 1
    return n_rows


def main() -> None:
    ledger = load_latest_ledger()
    verdict_map = build_verdict_map(ledger)

    summary_rows = collect_summary_rows(verdict_map)
    seed_rows = collect_seed_rows()
    kernel_rows = collect_kernel_rows()
    dynamics_rows = collect_training_dynamics_rows()
    forensics_rows = collect_failure_forensics_rows()

    summary_path = RESULTS_DIR / "imm_summary_metrics.csv"
    seed_path = RESULTS_DIR / "imm_seed_runs.csv"
    kernel_path = RESULTS_DIR / "imm_kernel_telemetry.csv"
    dynamics_path = RESULTS_DIR / "imm_training_dynamics.csv"
    forensics_path = RESULTS_DIR / "imm_failure_forensics.csv"

    write_csv(summary_path, SUMMARY_COLUMNS, summary_rows)
    write_csv(seed_path, SEED_COLUMNS, seed_rows)
    write_csv(kernel_path, KERNEL_COLUMNS, kernel_rows)
    write_csv(dynamics_path, TRAINING_DYNAMICS_COLUMNS, dynamics_rows)
    write_csv(forensics_path, FAILURE_FORENSICS_COLUMNS, forensics_rows)

    n_sum = validate_csv(
        summary_path,
        SUMMARY_COLUMNS,
        {
            "n_seeds", "active_params", "total_params", "embedding_params", "o1_state_bytes",
            "primary_score", "primary_score_sd", "secondary_score", "secondary_score_sd",
            "nll_or_loss", "nll_or_loss_sd", "cal_nll", "cal_nll_sd", "ece_15",
            "beta_diff", "beta_diff_sd", "auroc", "latency_ms", "memory_mb", "p_value_wilcoxon",
        },
        {"is_imm"},
    )
    n_seed = validate_csv(
        seed_path,
        SEED_COLUMNS,
        {
            "seed", "block_size", "active_params", "o1_state_bytes",
            "accuracy", "nll_or_loss", "cal_nll", "ece_15",
            "beta_fact", "beta_distractor", "beta_diff", "latency_ms", "memory_mb",
        },
        {"is_repeat", "is_imm"},
    )
    n_kern = validate_csv(
        kernel_path,
        KERNEL_COLUMNS,
        {
            "block_size", "batch_size", "seq_len_tokens", "n_blocks", "h_cab", "l_cab",
            "active_params", "o1_state_bytes", "latency_ms", "speedup_vs_baseline",
            "memory_mb", "bwd_smem_bytes", "max_fwd_diff", "max_rel_grad_err",
            "min_cos", "repeat_diff",
        },
        {"parity_pass"},
    )
    n_dyn = validate_csv(
        dynamics_path,
        TRAINING_DYNAMICS_COLUMNS,
        {
            "seed", "epoch", "train_loss", "val_loss", "val_acc", "val_0k_acc",
            "val_s1", "val_s2", "val_s3", "val_s4",
            "corpus_dead_slots_frac", "per_trace_active_slots_mean",
            "a_fact_mean", "a_distractor_mean", "a_diff", "w_kv_mean", "gamma_rot_mean",
            "pointer_step_rad_mean", "rho_ptr_mean", "kappa_ptr_mean",
            "occ_total_mean", "occ_max_slot_mean", "c_marshal_mean", "kappa_marshal_mean",
            "gamma_vip_mean", "b_open_mean", "backpressure_p_mean",
            "vip_score_fact_mean", "vip_score_distractor_mean",
            "eta_vip_mean", "b_bar_mean", "bar_sink_share_fact_mean", "bar_sink_share_distractor_mean",
            "turnover_delta_mean",
            "kv_to_lie_coupling_rms",
            "rms_lie_out", "rms_kv_out", "lie_to_kv_rms_ratio", "alpha_kv_mean", "min_eig_lambda",
            "grad_rms_lie_monoid", "grad_rms_iekf_theta_q", "grad_rms_kv_wk", "grad_rms_kv_wv",
            "grad_rms_gate_a", "grad_rms_kv2lie", "grad_rms_marshal_vip", "lie_to_kv_wk_grad_ratio",
        },
        {"is_final_epoch"},
    )
    n_for = validate_csv(
        forensics_path,
        FAILURE_FORENSICS_COLUMNS,
        {
            "metric_value", "gate_threshold",
            "write_slot_entropy_norm", "read_slot_entropy_norm", "max_slot_write_share",
            "corpus_dead_slots_frac", "dead_slots_frac", "per_trace_active_slots_mean",
            "key_offdiag_cos_rms", "n_total", "n_errors",
            "err_recency_trap_frac", "err_majority_collapse_frac",
            "err_write_retention_miss_frac", "err_read_composition_miss_frac",
            "err_unwritten_or_evicted_frac", "err_slot_collision_smear_frac",
            "err_isolated_readout_miss_frac",
            "a_fact_mean", "a_distractor_mean", "a_diff", "w_kv_mean", "gamma_rot_mean",
            "pointer_step_rad_mean", "rho_ptr_mean", "kappa_ptr_mean",
            "occ_total_mean", "occ_max_slot_mean", "c_marshal_mean", "kappa_marshal_mean",
            "gamma_vip_mean", "b_open_mean", "backpressure_p_mean",
            "vip_score_fact_mean", "vip_score_distractor_mean",
            "eta_vip_mean", "b_bar_mean", "bar_sink_share_fact_mean", "bar_sink_share_distractor_mean",
            "turnover_delta_mean",
            "kv_to_lie_coupling_rms",
            "rms_lie_out", "rms_kv_out", "lie_to_kv_rms_ratio", "alpha_kv_mean",
            "min_eig_lambda", "wall_clock_s",
        },
        {"gate_passed"},
    )

    print(f"imm_summary_metrics.csv: {n_sum} x {len(SUMMARY_COLUMNS)}")
    print(f"imm_seed_runs.csv: {n_seed} x {len(SEED_COLUMNS)}")
    print(f"imm_kernel_telemetry.csv: {n_kern} x {len(KERNEL_COLUMNS)}")
    print(f"imm_training_dynamics.csv: {n_dyn} x {len(TRAINING_DYNAMICS_COLUMNS)}")
    print(f"imm_failure_forensics.csv: {n_for} x {len(FAILURE_FORENSICS_COLUMNS)}")


if __name__ == "__main__":
    main()
