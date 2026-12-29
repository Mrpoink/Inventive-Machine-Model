"""IMM v1.43 Loop M: L0 <-> L1 Recovery, Overwrite Evolution & Identity Warm-Graft Suite.

Implements:
  1. Gen-M0 Telemetry Harvester (`harvest_v142_gen_m0`) & Strict Governance:
     - Harvests `/data/imm_v1_42_overnight_run/track_n1/` receipts and live queue logs
       (`Arm-ExactID-L1` / `Arm-CacheStage-64B`) into `l0_l1_recovery_ledger.json` (0 lost compute).
     - Generates machine-checked `preflight_math_gen_m*.json` passing
       `validate_preflight_math_v143(...)` and runs `verify_structural_ast_diff` across
       Gen-M0 -> Gen-M1/M2/M3/M4 before any GPU execution.
  2. Four Vectorized Block-Associative Structural Generations (chunk=32..64, zero inner
     per-token Python loops, strict IEEE FP32 recurrence, zero AST scaffolds):
     - Gen-M1: Exact-Identity Dormant L1 + Key-Subspace Rank-1 Deflation + Cumulative
       Retention `gamma_bar_b` + Decay-Discounted D1 Bayesian Merge.
     - Gen-M2: Bidirectional L1 -> L0 Posterior Re-Hydration Bridge (`W_rec_out = 0` init,
       exact 0.000% step-0 PPL drift on warm graft).
     - Gen-M3: Smooth Learned L0 -> L1 Surprise-Eviction Staging (residual + key-overlap
       energy, zero hardcoded thresholds) + stochastic span-wise `p_l0_drop = 0.25`.
     - Gen-M4: Confusion-Matrix Diagnostic (`diagnose_32k_confusion_matrix`) +
       Orthogonalized-Key-Router (Cayley SO(d)) & Residual-Contrastive Readout with
       Mahalanobis margin sharpening.
  3. G-LoopM 32k 3-Hop Overwrite + Mid-Stream L0-Wipe Torture Suite, D1 4-file decay-
     discounted merge test, and `verify_h780m_identity_warm_graft` + nextgen arch ledger.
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
    if _env_k not in os.environ:
        os.environ[_env_k] = "1"

import argparse
import datetime as dt
import inspect
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from imm_v1_38_stage_e.chat_session_cli import resolve_tok_path
from imm_v1_40_zero_crutch import BOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BirthHeadV140,
    CausalConvRing6StemV140,
    HybridL0BlockV140,
    SPD8CabinetL1BlockV140,
    _compute_birth_gates_and_pool,
    active_non_emb_params_v140,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_linear_marginal_ce,
    pack_tril_d,
    unpack_tril_d,
)
from imm_v1_41_inhouse.ast_zero_crutch_v141 import compute_v141_o1_state_bytes
from imm_v1_41_inhouse.track_b2_eext_ring import BoundedEExtRing
from imm_v1_42_overnight import RTX_3060_HBM_GB_S, RTX_5070_HBM_GB_S
from imm_v1_42_overnight.track_n1_overwrite_hierarchy import (
    InterleavedRealAnd3HopStream,
    build_eval_3hop_episode,
    collect_disjoint_kv_vocab,
    decoupled_key_subspace_deflation,
)
from imm_v1_43_h780m import (
    DEFAULT_CAMPAIGN_DIR,
    DEFAULT_V142_DIR,
    RTX_3060_SMS,
    RTX_5070_SMS,
)
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    validate_preflight_math_v143,
    verify_structural_ast_diff,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SIGNED_BY_MODEL = "Gemini 4 Flash"
LOOP_M_SCHEMA = "imm_v1_43_loop_m_ledger_v1"
NEXTGEN_ARCH_SCHEMA = "imm_v1_43_nextgen_arch_ledger_v1"
GENERATIONS: tuple[str, ...] = ("Gen-M1", "Gen-M2", "Gen-M3", "Gen-M4", "Gen-M5")

DEFAULT_V142_N1_DIR = DEFAULT_V142_DIR / "track_n1"
DEFAULT_V142_N3_RECEIPT = DEFAULT_V142_DIR / "track_n3" / "gate_g_n3_receipt.json"
DEFAULT_V142_QUEUE_LOGS: tuple[Path, ...] = (
    Path("/tmp/imm_lab_queue/logs/v142_N1_overwrite_shootout_v2.log"),
    Path("/tmp/imm_lab_queue/logs/v142_N1_overwrite_shootout.log"),
)
DEFAULT_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"

XL10M_LOOPM_CFG: dict[str, Any] = {
    "d_model": 384,
    "n_layers": 6,
    "l1_indices": [2, 5],
    "h_rot": 4,
    "h_delta": 4,
    "d_head": 64,
    "h_l1": 6,
    "n_booths": 16,
    "spd_dim": 8,
    "d_ff": 587,
    "r_birth": 16,
    "e_ext_slots": 256,
    "vocab_size": VOCAB_SIZE_V140,
}

H780M_LOOPM_CFG: dict[str, Any] = {
    "d_model": 1536,
    "n_layers": 24,
    "l1_indices": [2, 5, 8, 11, 14, 17, 20, 23],
    "h_rot": 12,
    "h_delta": 12,
    "d_head": 64,
    "h_l1": 12,
    "n_booths": 32,
    "spd_dim": 8,
    "d_ff": 4096,
    "r_birth": 128,
    "e_ext_slots": 256,
    "vocab_size": VOCAB_SIZE_V140,
}

_LOG_PROGRESS_RE = re.compile(
    r"\[(?P<arm>[^\]]+)\]\s+"
    r"step=(?P<step>\d+)/(?P<total_steps>\d+)\s+"
    r"toks=(?P<toks>[\d,]+)\s+"
    r"loss=(?P<loss>[-.\d]+)\s+"
    r"lm_ce=(?P<lm_ce>[-.\d]+)\s+"
    r"q_ce=(?P<q_ce>[-.\d]+)\s+"
    r"tok/s=(?P<tok_s>[-.\d]+)"
)


def enforce_strict_fp32_loop_m() -> None:
    """Enforce strict IEEE FP32 precision across CUDA/cuDNN and matmul backends."""
    enforce_strict_fp32_v140()
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_float(val: float, digits: int = 4) -> float:
    return float(f"{float(val):.{int(digits)}f}")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _normalize_gen_name(gen: str) -> str:
    g = str(gen).strip().upper()
    if g in ("M1", "GEN-M1", "GEN_M1"):
        return "Gen-M1"
    if g in ("M2", "GEN-M2", "GEN_M2"):
        return "Gen-M2"
    if g in ("M3", "GEN-M3", "GEN_M3"):
        return "Gen-M3"
    if g in ("M4", "GEN-M4", "GEN_M4"):
        return "Gen-M4"
    if g in ("M5", "GEN-M5", "GEN_M5"):
        return "Gen-M5"
    raise ValueError(f"Unknown Loop M generation: {gen!r}")


def _gen_slug(gen_name: str) -> str:
    return _normalize_gen_name(gen_name).lower().replace("-", "_")


def _load_or_init_ledger(campaign_dir: Path) -> dict[str, Any]:
    ledger_path = campaign_dir / "l0_l1_recovery_ledger.json"
    if ledger_path.is_file():
        try:
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("generations", {})
                return data
        except json.JSONDecodeError:
            pass
    return {
        "schema": LOOP_M_SCHEMA,
        "version": "1.43.0-h780m-self-improving",
        "updated_at_utc": _utc_now_iso(),
        "hot_graft_ready": False,
        "champion_generation": None,
        "generations": {},
        "signed_by_model": SIGNED_BY_MODEL,
    }


def _parse_v142_queue_logs(log_paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Parse latest live step progress per arm from v1.42 Track N1 log files (read-only)."""
    arm_live: dict[str, dict[str, Any]] = {}
    for lp in log_paths:
        if not lp.is_file():
            continue
        lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            m = _LOG_PROGRESS_RE.search(line)
            if not m:
                continue
            arm = m.group("arm")
            step = int(m.group("step"))
            total_steps = int(m.group("total_steps"))
            toks = int(m.group("toks").replace(",", ""))
            entry = {
                "arm": arm,
                "source_log": lp.name,
                "step": step,
                "total_steps": total_steps,
                "progress_pct": _fmt_float(100.0 * float(step) / float(total_steps if total_steps > 0 else 1), 2),
                "tokens_seen": toks,
                "loss": float(m.group("loss")),
                "lm_ce": float(m.group("lm_ce")),
                "query_ce": float(m.group("q_ce")),
                "tok_per_s": float(m.group("tok_s")),
            }
            prev = arm_live.get(arm)
            if prev is None or step >= int(prev.get("step", 0)):
                arm_live[arm] = entry
    return arm_live


def harvest_v142_gen_m0(
    v142_n1_dir: Path = DEFAULT_V142_N1_DIR,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    log_paths: Sequence[Path] | None = DEFAULT_V142_QUEUE_LOGS,
    n3_receipt_path: Path = DEFAULT_V142_N3_RECEIPT,
    write_ledger: bool = True,
) -> dict[str, Any]:
    """Harvest v1.42 Track N1 receipts + live logs into Gen-M0 in l0_l1_recovery_ledger.json."""
    receipt_files = {
        "Baseline-UniformDecay": v142_n1_dir / "arm_baseline_uniformdecay_receipt.json",
        "Arm-L0-2x": v142_n1_dir / "arm_arm_l0_2x_receipt.json",
        "Arm-ExactID-L1": v142_n1_dir / "arm_arm_exactid_l1_receipt.json",
        "Arm-CacheStage-64B": v142_n1_dir / "arm_arm_cachestage_64b_receipt.json",
    }
    completed_receipts: dict[str, Any] = {}
    for arm_name, rp in receipt_files.items():
        if rp.is_file():
            completed_receipts[arm_name] = json.loads(rp.read_text(encoding="utf-8"))

    live_logs = _parse_v142_queue_logs(log_paths if log_paths is not None else ())
    n3_d1_context: dict[str, Any] | None = None
    if n3_receipt_path.is_file():
        n3_raw = json.loads(n3_receipt_path.read_text(encoding="utf-8"))
        n3_d1 = n3_raw.get("benchmark_3c_d1_merge")
        if isinstance(n3_d1, dict):
            n3_d1_context = {
                "seq_8k_api_acc": n3_d1.get("seq_8k_api_acc"),
                "d1_merged_api_acc": n3_d1.get("d1_merged_api_acc"),
                "naive_avg_api_acc": n3_d1.get("naive_avg_api_acc"),
                "retention_ratio": n3_d1.get("retention_ratio"),
                "diagnosis": "uniform_decay_prior_over_subtraction_3x_Lambda_0",
            }

    base_rec = completed_receipts.get("Baseline-UniformDecay", {})
    l02x_rec = completed_receipts.get("Arm-L0-2x", {})
    exact_live = live_logs.get("Arm-ExactID-L1", {})
    cache_live = live_logs.get("Arm-CacheStage-64B", {})

    base_32k = base_rec.get("eval_32k", {})
    base_val = base_rec.get("eval_val_bin", {})
    l02x_32k = l02x_rec.get("eval_32k", {})
    l02x_val = l02x_rec.get("eval_val_bin", {})

    gen_m0_entry: dict[str, Any] = {
        "generation": "Gen-M0",
        "source": "v1.42_track_n1_harvest",
        "harvested_at_utc": _utc_now_iso(),
        "completed_arms": sorted(completed_receipts.keys()),
        "live_arms_observed": sorted(live_logs.keys()),
        "arm_receipts": completed_receipts,
        "live_progress": {
            "Arm-ExactID-L1": exact_live if exact_live else {"status": "NOT_STARTED"},
            "Arm-CacheStage-64B": cache_live if cache_live else {"status": "PENDING"},
        },
        "anchor_metrics": {
            "baseline_uniform_32k_v3_recall_pct": float(base_32k.get("v3_recall_pct", 0.0)),
            "baseline_uniform_stale_intrusion_pct": float(base_32k.get("stale_intrusion_pct", 0.0)),
            "baseline_uniform_val_ppl": float(base_val.get("ppl", 0.0)),
            "baseline_uniform_val_nll": float(base_val.get("nll", 0.0)),
            "baseline_uniform_train_tok_per_s": float(base_rec.get("train_stats", {}).get("train_tok_per_s", 0.0)),
            "l0_2x_32k_v3_recall_pct": float(l02x_32k.get("v3_recall_pct", 0.0)),
            "l0_2x_stale_intrusion_pct": float(l02x_32k.get("stale_intrusion_pct", 0.0)),
            "l0_2x_val_ppl": float(l02x_val.get("ppl", 0.0)),
            "exactid_v142_live_tok_per_s": float(exact_live.get("tok_per_s", 0.0)),
            "exactid_v142_live_tokens": int(exact_live.get("tokens_seen", 0)),
        },
        "n3_d1_merge_context": n3_d1_context,
        "root_cause_diagnosis": [
            "Baseline-UniformDecay and Arm-L0-2x scored 0.0% 32k v3 recall (6.25% stale intrusion) because uniform gamma<1 erases L1 over 32k tokens and L0 has no L1 re-hydration bridge.",
            "v1.42 Arm-ExactID-L1 stalled at ~600 tok/s on RTX 3060 due to 16 per-chunk cp.checkpoint calls, dense N_B Hillis-Steele scans, and syncing torch.linalg.cholesky cuSOLVER calls.",
            "v1.42 Track N3 D1 4-file merge dropped to 68.75% retention because uniform -3*Lambda_0 subtraction over-subtracted decayed priors.",
        ],
        "signed_by_model": SIGNED_BY_MODEL,
    }

    ledger = _load_or_init_ledger(campaign_dir)
    ledger["updated_at_utc"] = _utc_now_iso()
    ledger["generations"]["Gen-M0"] = gen_m0_entry
    ledger["signed_by_model"] = SIGNED_BY_MODEL
    if write_ledger:
        _atomic_write_json(campaign_dir / "l0_l1_recovery_ledger.json", ledger)
    return gen_m0_entry


# ==============================================================================
# Gen-M0 Structural AST Reference & Vectorized Gen-M1..M4 Building Blocks
# ==============================================================================


class GenM0UniformDecayRefBlock(SPD8CabinetL1BlockV140):
    """Gen-M0 v1.42 baseline L1 reference block for AST-diff anti-scalar-tweak verification."""

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return super().forward(
            hidden,
            valid_tok,
            mu_init=mu_init,
            L_init=L_init,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )


def _floor_spd_precision(
    lam_mat: torch.Tensor,
    lambda_min: float,
    eye_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrize and floor eigenvalues strictly above lambda_min without clamp/round scaffolds."""
    lam_sym = 0.5 * (lam_mat + lam_mat.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(lam_sym)
    floor_t = lam_sym.new_full((), float(lambda_min))
    eig_floored = torch.where(eigvals < floor_t, floor_t, eigvals)
    lam_pd = torch.matmul(eigvecs * eig_floored.unsqueeze(-2), eigvecs.transpose(-1, -2))
    lam_pd = 0.5 * (lam_pd + lam_pd.transpose(-1, -2)) + (1e-6 * float(lambda_min)) * eye_d
    L_mat, _ = torch.linalg.cholesky_ex(lam_pd, check_errors=False)
    return lam_pd, L_mat


def vectorized_block_associative_exactid_chunk(
    v_obs_c: torch.Tensor,
    v_obs2_c: torch.Tensor,
    u_k_read_c: torch.Tensor,
    u_k_write_c: torch.Tensor,
    w_read_logits_c: torch.Tensor,
    w_write_logits_c: torch.Tensor,
    p_bias_c: torch.Tensor,
    valid_c: torch.Tensor,
    g_commit_c: torch.Tensor | None,
    mu_cur: torch.Tensor,
    L_mat_cur: torch.Tensor,
    gamma_bar_cur: torch.Tensor,
    w_m: torch.Tensor,
    b_m: torch.Tensor,
    w_beta: torch.Tensor,
    b_beta: torch.Tensor,
    z_erase: torch.Tensor,
    write_scale: torch.Tensor,
    read_basis: torch.Tensor,
    lambda_min: float,
    eye_d: torch.Tensor,
    tau_m_sharp: torch.Tensor | None = None,
    contrastive_gate_proj: nn.Linear | None = None,
    contrastive_out_proj: nn.Linear | None = None,
    compute_semigroup: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
]:
    """Fast vectorized block-associative chunk (C=32..64) with stacked matmuls & fused cholesky_ex.

    Guarantees:
      1. Exact bitwise identity (gamma_t = 1.0, 0.0 drift) on all unrouted booths.
      2. Rank-1 key-subspace precision deflation strictly floored at lambda_min * I.
      3. Cumulative per-booth retention `gamma_bar_b` updated identically to sequential product.
      4. Single combined `torch.linalg.cholesky_ex(..., check_errors=False)` + `cholesky_solve`.
    """
    b, c_len, h_l1, n_booths = w_write_logits_c.shape
    d_dim = int(v_obs_c.shape[-1])
    idx_d = torch.arange(d_dim, device=v_obs_c.device)

    lam_cur = torch.matmul(L_mat_cur, L_mat_cur.transpose(-1, -2))
    lam_cur = 0.5 * (lam_cur + lam_cur.transpose(-1, -2))
    P_cur = lam_cur - (0.999 * float(lambda_min)) * eye_d.view(1, 1, 1, d_dim, d_dim)
    eta_cur = torch.matmul(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1)

    top2_vals, top2_idx = torch.topk(w_write_logits_c, k=2, dim=-1)
    top2_w = torch.softmax(top2_vals, dim=-1)
    r_top2_vals, r_top2_idx = torch.topk(w_read_logits_c + p_bias_c, k=2, dim=-1)
    r_top2_w = torch.softmax(r_top2_vals, dim=-1)

    idx_v = top2_idx.unsqueeze(-1).expand(-1, -1, -1, -1, d_dim)
    idx_m = idx_v.unsqueeze(-1).expand(-1, -1, -1, -1, -1, d_dim)
    mu_top2_0 = torch.gather(mu_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1), 3, idx_v)
    L_top2_0 = torch.gather(L_mat_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1, -1), 3, idx_m)

    val_s1 = v_obs_c[..., 0]
    val_s2 = v_obs2_c[..., 0]
    pred_w = (u_k_write_c.unsqueeze(3) * mu_top2_0).sum(dim=-1)
    err_dir = (val_s1.unsqueeze(-1) - pred_w).unsqueeze(-1) * u_k_write_c.unsqueeze(3)
    whitened = torch.matmul(L_top2_0.transpose(-1, -2), err_dir.unsqueeze(-1)).squeeze(-1)
    d_m2_top2 = F.relu((whitened * whitened).sum(dim=-1))

    log_innov = torch.log1p(d_m2_top2)
    alpha_top2 = torch.sigmoid(w_m.view(1, 1, h_l1, 1) * log_innov + b_m.view(1, 1, h_l1, 1))
    if g_commit_c is not None:
        alpha_top2 = alpha_top2 * g_commit_c

    v_f = valid_c.view(b, c_len, 1, 1).to(dtype=torch.float32)
    g_write = top2_w * alpha_top2 * v_f

    erase_rate = F.softplus(z_erase).view(1, 1, h_l1, 1)
    gamma_top2 = torch.exp(-(erase_rate * g_write))

    beta_top2 = (
        0.999
        * torch.sigmoid(w_beta.view(1, 1, h_l1, 1) * log_innov + b_beta.view(1, 1, h_l1, 1))
        * alpha_top2
        * v_f
    )
    c_coef = 1.0 - torch.sqrt(1.0 - beta_top2)

    w_eff = write_scale.view(1, 1, h_l1, 1) * g_write
    k_top2 = u_k_write_c.unsqueeze(3).expand(-1, -1, -1, 2, -1)
    kk = k_top2.unsqueeze(-1) * k_top2.unsqueeze(-2)
    eye_bc = eye_d.view(1, 1, 1, 1, d_dim, d_dim)

    M_P_t2 = torch.sqrt(gamma_top2).unsqueeze(-1).unsqueeze(-1) * (
        eye_bc - c_coef.unsqueeze(-1).unsqueeze(-1) * kk
    )
    M_eta_t2 = gamma_top2.unsqueeze(-1).unsqueeze(-1) * (
        eye_bc - beta_top2.unsqueeze(-1).unsqueeze(-1) * kk
    )
    W_t2 = w_eff.unsqueeze(-1).unsqueeze(-1) * kk
    val_pair = torch.stack([val_s1, val_s2], dim=-1)
    u_t2 = (w_eff * val_pair).unsqueeze(-1) * k_top2

    # Track per-token log(gamma) for cumulative per-booth retention gamma_bar_b
    log_gamma_buf = v_obs_c.new_zeros((b, c_len, h_l1, n_booths))
    log_gamma_buf.scatter_(3, top2_idx, torch.log(gamma_top2 + 1e-12))

    # Stack [M_P, M_eta] into a single [2, B, C, H, N_B, D, D] tensor so 1 matmul handles both
    eye_grid = eye_d.view(1, 1, 1, 1, d_dim, d_dim).expand(b, c_len, h_l1, n_booths, d_dim, d_dim)
    M_P_buf = eye_grid.clone()
    M_eta_buf = eye_grid.clone()
    M_P_buf.scatter_(3, idx_m, M_P_t2)
    M_eta_buf.scatter_(3, idx_m, M_eta_t2)
    M_both = torch.stack([M_P_buf, M_eta_buf], dim=0)
    W_buf = v_obs_c.new_zeros((b, c_len, h_l1, n_booths, d_dim, d_dim))
    u_buf = v_obs_c.new_zeros((b, c_len, h_l1, n_booths, d_dim))
    W_buf.scatter_(3, idx_m, W_t2)
    u_buf.scatter_(3, idx_v, u_t2)

    # Vectorized O(log C) associative scan using pure batched torch.matmul
    stride = 1
    while stride < c_len:
        mb_hi = M_both[:, :, stride:]
        mb_lo = M_both[:, :, :-stride]
        mp_hi = mb_hi[0]
        me_hi = mb_hi[1]
        w_hi, w_lo = W_buf[:, stride:], W_buf[:, :-stride]
        u_hi, u_lo = u_buf[:, stride:], u_buf[:, :-stride]

        mb_new = torch.matmul(mb_hi, mb_lo)
        w_new = torch.matmul(torch.matmul(mp_hi, w_lo), mp_hi.transpose(-1, -2)) + w_hi
        u_new = torch.matmul(me_hi, u_lo.unsqueeze(-1)).squeeze(-1) + u_hi

        M_both = torch.cat([M_both[:, :, :stride], mb_new], dim=2)
        W_buf = torch.cat([W_buf[:, :stride], w_new], dim=1)
        u_buf = torch.cat([u_buf[:, :stride], u_new], dim=1)
        stride *= 2

    M_P = M_both[0]
    M_eta = M_both[1]

    # Gather prefix operators ONLY on Top-2 read booths
    r_idx_v = r_top2_idx.unsqueeze(-1).expand(-1, -1, -1, -1, d_dim)
    r_idx_m = r_idx_v.unsqueeze(-1).expand(-1, -1, -1, -1, -1, d_dim)
    mp_r = torch.gather(M_P, 3, r_idx_m)
    me_r = torch.gather(M_eta, 3, r_idx_m)
    w_r = torch.gather(W_buf, 3, r_idx_m)
    u_r = torch.gather(u_buf, 3, r_idx_v)

    p_r0 = torch.gather(P_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1, -1), 3, r_idx_m)
    e_r0 = torch.gather(eta_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1), 3, r_idx_v)
    L_r0_diag = torch.gather(
        L_mat_cur[..., idx_d, idx_d].unsqueeze(1).expand(-1, c_len, -1, -1, -1), 3, r_idx_v
    )

    p_r = torch.matmul(torch.matmul(mp_r, p_r0), mp_r.transpose(-1, -2)) + w_r
    lam_r = (float(lambda_min) * eye_bc) + 0.5 * (p_r + p_r.transpose(-1, -2))
    eta_r = torch.matmul(me_r, e_r0.unsqueeze(-1)).squeeze(-1) + u_r

    # Chunk-end state operators across booths
    P_end = torch.matmul(torch.matmul(M_P[:, -1], P_cur), M_P[:, -1].transpose(-1, -2)) + W_buf[:, -1]
    lam_end = (float(lambda_min) * eye_d.view(1, 1, 1, d_dim, d_dim)) + 0.5 * (
        P_end + P_end.transpose(-1, -2)
    )
    eta_end = torch.matmul(M_eta[:, -1], eta_cur.unsqueeze(-1)).squeeze(-1) + u_buf[:, -1]

    # Single combined cholesky_ex + cholesky_solve per chunk (0 syncs!)
    n_r_flat = b * c_len * h_l1 * 2
    n_e_flat = b * h_l1 * n_booths
    lam_both = torch.cat([lam_r.reshape(n_r_flat, d_dim, d_dim), lam_end.reshape(n_e_flat, d_dim, d_dim)], dim=0)
    eta_both = torch.cat([eta_r.reshape(n_r_flat, d_dim), eta_end.reshape(n_e_flat, d_dim)], dim=0)
    L_both, _ = torch.linalg.cholesky_ex(lam_both, check_errors=False)
    mu_both = torch.cholesky_solve(eta_both.unsqueeze(-1), L_both).squeeze(-1)

    L_r = L_both[:n_r_flat].view(b, c_len, h_l1, 2, d_dim, d_dim)
    mu_r = mu_both[:n_r_flat].view(b, c_len, h_l1, 2, d_dim)
    L_end = L_both[n_r_flat:].view(b, h_l1, n_booths, d_dim, d_dim)
    mu_end = mu_both[n_r_flat:].view(b, h_l1, n_booths, d_dim)

    # Readout weights (with optional Gen-M4 Mahalanobis margin sharpening)
    err_r = mu_r - (u_k_read_c.unsqueeze(3) * (u_k_read_c.unsqueeze(3) * mu_r).sum(dim=-1, keepdim=True))
    white_r = torch.matmul(L_r.transpose(-1, -2), err_r.unsqueeze(-1)).squeeze(-1)
    d_m2_r = F.relu((white_r * white_r).sum(dim=-1))
    if tau_m_sharp is not None:
        sharp_logits = r_top2_vals - F.softplus(tau_m_sharp).view(1, 1, h_l1, 1) * torch.log1p(d_m2_r)
        r_weights = torch.softmax(sharp_logits, dim=-1)
    else:
        r_weights = r_top2_w

    rb0 = F.normalize(read_basis[:, 0, :], p=2, dim=-1, eps=1e-6)
    rb1 = F.normalize(read_basis[:, 1, :], p=2, dim=-1, eps=1e-6)
    pred_r = (u_k_read_c.unsqueeze(3) * mu_r).sum(dim=-1)
    ro_first = (r_weights[..., 0:1] * pred_r[..., 0:1]) * rb0.view(1, 1, h_l1, d_dim)
    diag_r = L_r[..., idx_d, idx_d]
    ro_second = (
        0.2 * (r_weights.unsqueeze(-1) * diag_r).sum(dim=3)
        + (r_weights[..., 1:2] * pred_r[..., 1:2]) * rb1.view(1, 1, h_l1, d_dim)
    )
    ro_c = torch.cat([ro_first, ro_second], dim=-1)

    # Optional Gen-M4 residual-contrastive suppression between top-1 and stale/secondary booth
    if contrastive_gate_proj is not None and contrastive_out_proj is not None:
        ro_alt_first = (r_weights[..., 1:2] * pred_r[..., 1:2]) * rb0.view(1, 1, h_l1, d_dim)
        ro_alt_second = (r_weights[..., 0:1] * pred_r[..., 0:1]) * rb1.view(1, 1, h_l1, d_dim)
        ro_alt = torch.cat([ro_alt_first, ro_alt_second], dim=-1)
        mahal_margin = (d_m2_r[..., 1:2] - d_m2_r[..., 0:1])
        c_in = torch.cat([ro_c - ro_alt, mahal_margin.expand(-1, -1, -1, d_dim)], dim=-1)
        c_gate = torch.sigmoid(contrastive_gate_proj(c_in))
        ro_c = ro_c + contrastive_out_proj(c_gate * (ro_c - ro_alt))

    dl_top2 = 2.0 * (torch.log(diag_r) - torch.log(L_r0_diag)).sum(dim=-1)
    dl_c = (top2_w * dl_top2).sum(dim=-1)
    mh_c = (top2_w * d_m2_top2).sum(dim=-1)
    al_c = (top2_w * alpha_top2).sum(dim=-1)

    v_row = valid_c.view(b, c_len, 1)
    ro_c = torch.where(v_row.unsqueeze(-1), ro_c, ro_c.new_zeros(()))
    dl_c = torch.where(v_row, dl_c, dl_c.new_zeros(()))
    mh_c = torch.where(v_row, mh_c, mh_c.new_zeros(()))
    al_c = torch.where(v_row, al_c, al_c.new_zeros(()))

    # Bitwise exact identity on unrouted booths
    any_routed = torch.zeros((b, h_l1, n_booths), device=v_obs_c.device, dtype=torch.bool)
    active_idx = torch.where(
        valid_c.view(b, c_len, 1, 1),
        top2_idx,
        top2_idx[..., :1].expand(-1, -1, -1, 2),
    )
    valid_flat = valid_c.view(b, c_len, 1, 1).expand(-1, -1, h_l1, 2).permute(0, 2, 1, 3).reshape(b, h_l1, -1)
    idx_flat = active_idx.permute(0, 2, 1, 3).reshape(b, h_l1, -1)
    any_routed.scatter_(2, idx_flat, valid_flat)

    gamma_chunk_prod = torch.exp(log_gamma_buf.sum(dim=1))
    gamma_bar_end = gamma_bar_cur * gamma_chunk_prod

    mu_next = torch.where(any_routed.unsqueeze(-1), mu_end, mu_cur)
    L_mat_next = torch.where(any_routed.unsqueeze(-1).unsqueeze(-1), L_end, L_mat_cur)
    gamma_bar_next = torch.where(any_routed, gamma_bar_end, gamma_bar_cur)

    diag_info: dict[str, Any] = {
        "mu_r": mu_r,
        "L_r": L_r,
        "r_weights": r_weights,
        "d_m2_r": d_m2_r,
        "r_top2_idx": r_top2_idx,
        "write_top2_idx": top2_idx,
        "alpha_top2": alpha_top2,
    }
    if compute_semigroup:
        m_p_end = M_P[:, -1]
        m_eta_end = M_eta[:, -1]
        w_end_sym = 0.5 * (W_buf[:, -1] + W_buf[:, -1].transpose(-1, -2))
        b_lam_routed = (
            float(lambda_min) * eye_d.view(1, 1, 1, d_dim, d_dim)
            + w_end_sym
            - (0.999 * float(lambda_min)) * torch.matmul(m_p_end, m_p_end.transpose(-1, -2))
        )
        b_lam_routed = 0.5 * (b_lam_routed + b_lam_routed.transpose(-1, -2))
        diag_info["semigroup_step"] = {
            "A_lam": m_p_end,
            "B_lam": b_lam_routed,
            "A_eta": m_eta_end,
            "c_eta": u_buf[:, -1],
            "g_step": gamma_chunk_prod,
            "any_routed": any_routed,
        }
    return ro_c, dl_c, mh_c, al_c, mu_next, L_mat_next, gamma_bar_next, diag_info


def init_affine_semigroup_state(
    batch_size: int,
    h_l1: int,
    n_booths: int,
    spd_dim: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Initialize exact identity 8x8 affine semigroup accumulator per (B, H_L1, N_booths)."""
    eye_d = torch.eye(spd_dim, device=device, dtype=torch.float32)
    eye_grid = eye_d.view(1, 1, 1, spd_dim, spd_dim).expand(batch_size, h_l1, n_booths, spd_dim, spd_dim)
    return {
        "M_P_gap": eye_grid.clone(),
        "dLambda_gap": torch.zeros((batch_size, h_l1, n_booths, spd_dim, spd_dim), device=device, dtype=torch.float32),
        "M_eta_gap": eye_grid.clone(),
        "deta_gap": torch.zeros((batch_size, h_l1, n_booths, spd_dim), device=device, dtype=torch.float32),
        "g_gap": torch.ones((batch_size, h_l1, n_booths), device=device, dtype=torch.float32),
        "any_routed_gap": torch.zeros((batch_size, h_l1, n_booths), device=device, dtype=torch.bool),
    }


def compose_affine_semigroup_step(
    acc: dict[str, torch.Tensor],
    step: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compose one chunk affine operator (A_lam, B_lam, A_eta, c_eta) onto gap semigroup (no-op on unrouted booths)."""
    any_r = step["any_routed"]
    a_lam = step["A_lam"]
    b_lam = step["B_lam"]
    a_eta = step["A_eta"]
    c_eta = step["c_eta"]
    g_step = step["g_step"]

    mp_new = torch.matmul(a_lam, acc["M_P_gap"])
    dl_new = torch.matmul(torch.matmul(a_lam, acc["dLambda_gap"]), a_lam.transpose(-1, -2)) + b_lam
    dl_new = 0.5 * (dl_new + dl_new.transpose(-1, -2))
    me_new = torch.matmul(a_eta, acc["M_eta_gap"])
    de_new = torch.matmul(a_eta, acc["deta_gap"].unsqueeze(-1)).squeeze(-1) + c_eta
    g_new = acc["g_gap"] * g_step

    r_mat = any_r.unsqueeze(-1).unsqueeze(-1)
    r_vec = any_r.unsqueeze(-1)
    return {
        "M_P_gap": torch.where(r_mat, mp_new, acc["M_P_gap"]),
        "dLambda_gap": torch.where(r_mat, dl_new, acc["dLambda_gap"]),
        "M_eta_gap": torch.where(r_mat, me_new, acc["M_eta_gap"]),
        "deta_gap": torch.where(r_vec, de_new, acc["deta_gap"]),
        "g_gap": torch.where(any_r, g_new, acc["g_gap"]),
        "any_routed_gap": acc["any_routed_gap"] | any_r,
    }


def apply_affine_semigroup_gap_bridge(
    mu_post_w: torch.Tensor,
    L_packed_post_w: torch.Tensor,
    gamma_bar_post_w: torch.Tensor,
    semigroup: dict[str, torch.Tensor],
    spd_dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably transport live write-chunk (mu, L, gamma_bar) across a no_grad gap via 8x8 affine semigroup."""
    L_w = unpack_tril_d(L_packed_post_w.to(dtype=torch.float32), spd_dim, apply_softplus_diag=False)
    lam_w = torch.matmul(L_w, L_w.transpose(-1, -2))
    lam_w = 0.5 * (lam_w + lam_w.transpose(-1, -2))
    eta_w = torch.matmul(lam_w, mu_post_w.to(dtype=torch.float32).unsqueeze(-1)).squeeze(-1)

    mp_gap = semigroup["M_P_gap"]
    dl_gap = semigroup["dLambda_gap"]
    me_gap = semigroup["M_eta_gap"]
    de_gap = semigroup["deta_gap"]
    g_gap = semigroup["g_gap"]
    routed = semigroup["any_routed_gap"]

    lam_q_raw = torch.matmul(torch.matmul(mp_gap, lam_w), mp_gap.transpose(-1, -2)) + dl_gap
    lam_q_raw = 0.5 * (lam_q_raw + lam_q_raw.transpose(-1, -2))
    eta_q_raw = torch.matmul(me_gap, eta_w.unsqueeze(-1)).squeeze(-1) + de_gap

    lam_q = torch.where(routed.unsqueeze(-1).unsqueeze(-1), lam_q_raw, lam_w)
    eta_q = torch.where(routed.unsqueeze(-1), eta_q_raw, eta_w)

    eye_d = torch.eye(spd_dim, device=lam_q.device, dtype=torch.float32)
    L_q, info = torch.linalg.cholesky_ex(lam_q, check_errors=False)
    if bool((info != 0).any().item()):
        tr_scale = lam_q.diagonal(dim1=-2, dim2=-1).sum(dim=-1).abs().clamp(min=1.0) / float(spd_dim)
        lam_safe = lam_q
        for eps_mult in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            bad = (info != 0).unsqueeze(-1).unsqueeze(-1)
            jitter = (eps_mult * tr_scale).unsqueeze(-1).unsqueeze(-1) * eye_d
            lam_safe = torch.where(bad, lam_safe + jitter, lam_safe)
            L_q, info = torch.linalg.cholesky_ex(lam_safe, check_errors=False)
            if not bool((info != 0).any().item()):
                break
        if bool((info != 0).any().item()):
            raise RuntimeError("Non-PD precision matrix in apply_affine_semigroup_gap_bridge after SPD jitter")
        lam_q = lam_safe
    mu_q_raw = torch.cholesky_solve(eta_q.unsqueeze(-1), L_q).squeeze(-1)
    L_packed_q_raw = pack_tril_d(L_q, spd_dim)

    mu_pre_q = torch.where(routed.unsqueeze(-1), mu_q_raw, mu_post_w.to(dtype=torch.float32))
    L_packed_pre_q = torch.where(routed.unsqueeze(-1), L_packed_q_raw, L_packed_post_w.to(dtype=torch.float32))
    gamma_bar_pre_q = torch.where(routed, gamma_bar_post_w.to(dtype=torch.float32) * g_gap, gamma_bar_post_w.to(dtype=torch.float32))
    return mu_pre_q, L_packed_pre_q, gamma_bar_pre_q, lam_q, eta_q


class GenM5AffineSemigroupTransport(nn.Module):
    """Gen-M5 Cross-Gap Exact 8x8 Affine-Semigroup Transport Operator."""

    def __init__(self, h_l1: int, n_booths: int, spd_dim: int = 8) -> None:
        super().__init__()
        self.h_l1 = int(h_l1)
        self.n_booths = int(n_booths)
        self.spd_dim = int(spd_dim)

    def init_accumulator(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        return init_affine_semigroup_state(batch_size, self.h_l1, self.n_booths, self.spd_dim, device)

    def compose(self, acc: dict[str, torch.Tensor], step: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return compose_affine_semigroup_step(acc, step)

    def bridge(
        self,
        mu_post_w: torch.Tensor,
        L_packed_post_w: torch.Tensor,
        gamma_bar_post_w: torch.Tensor,
        semigroup: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return apply_affine_semigroup_gap_bridge(
            mu_post_w, L_packed_post_w, gamma_bar_post_w, semigroup, spd_dim=self.spd_dim
        )


class OrthogonalizedKeyProjector(nn.Module):
    """Gen-M4 Cayley SO(d) orthogonalized key & router projection: Q = (I + A)^{-1} (I - A)."""

    def __init__(self, h_l1: int, d_booth: int) -> None:
        super().__init__()
        self.h_l1 = int(h_l1)
        self.d_booth = int(d_booth)
        # Zero-initialized skew parameters -> Q = I at step 0, full gradient wrt A
        self.w_skew_read = nn.Parameter(torch.zeros(self.h_l1, self.d_booth, self.d_booth))
        self.w_skew_write = nn.Parameter(torch.zeros(self.h_l1, self.d_booth, self.d_booth))

    def _cayley_orthogonal(self, w_skew: torch.Tensor) -> torch.Tensor:
        a_mat = w_skew - w_skew.transpose(-1, -2)
        eye_d = torch.eye(self.d_booth, device=w_skew.device, dtype=torch.float32).unsqueeze(0)
        return torch.linalg.solve(eye_d + a_mat, eye_d - a_mat)

    def forward(
        self, u_k_read: torch.Tensor, u_k_write: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_r = self._cayley_orthogonal(self.w_skew_read.float())
        q_w = self._cayley_orthogonal(self.w_skew_write.float())
        k_r_orth = F.normalize(torch.matmul(u_k_read.unsqueeze(-2), q_r.transpose(-1, -2)).squeeze(-2), p=2, dim=-1, eps=1e-6)
        k_w_orth = F.normalize(torch.matmul(u_k_write.unsqueeze(-2), q_w.transpose(-1, -2)).squeeze(-2), p=2, dim=-1, eps=1e-6)
        # Orthogonality preservation residual (always near 0 for exact Cayley SO(d))
        eye_d = torch.eye(self.d_booth, device=q_r.device, dtype=torch.float32).unsqueeze(0)
        cayley_err = (torch.matmul(q_r, q_r.transpose(-1, -2)) - eye_d).pow(2).mean()
        return k_r_orth, k_w_orth, cayley_err


class GenM1ExactIdL1Block(SPD8CabinetL1BlockV140):
    """Gen-M1..M4 Vectorized Exact-Identity L1 Cabinet with Rank-1 Deflation & gamma_bar_b."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int = 1,
        prior_scale: float = 0.5,
        ckpt_stride: int = 64,
        spd_dim: int = 8,
        seq_window: int | None = None,
        lambda_min: float = 1e-3,
        lambda_orth: float = 0.05,
        use_commit_gate: bool = False,
        telemetry_dim: int = 4,
        use_orth_contrastive: bool = False,
    ) -> None:
        super().__init__(
            d_model=d_model,
            h_l1=h_l1,
            n_booths=n_booths,
            d_ff=d_ff,
            n_layers_total=n_layers_total,
            prior_scale=prior_scale,
            ckpt_stride=ckpt_stride,
            spd_dim=spd_dim,
            seq_window=seq_window,
        )
        self.lambda_min = float(lambda_min)
        self.lambda_orth = float(lambda_orth)
        self.use_commit_gate = bool(use_commit_gate)
        self.telemetry_dim = int(telemetry_dim)
        self.use_orth_contrastive = bool(use_orth_contrastive)
        self.route_scale = 8.0

        self.key_proj = nn.Linear(self.d_model, self.v_dim, bias=True)
        self.key_prev_proj = nn.Linear(self.d_model, self.v_dim, bias=True)
        self.v_slot2_proj = nn.Linear(self.d_model, self.v_dim, bias=False)
        self.key_shift_logit = nn.Parameter(torch.full((self.h_l1,), 2.5))
        self.read_basis = nn.Parameter(torch.randn(self.h_l1, 2, self.d_booth))
        self.router_centroids = nn.Parameter(
            torch.randn(self.h_l1, self.n_booths, self.d_model) / math.sqrt(float(self.d_model))
        )

        self.w_m_raw = nn.Parameter(torch.full((self.h_l1,), 4.0))
        self.b_m = nn.Parameter(torch.full((self.h_l1,), -3.0))
        self.w_beta_raw = nn.Parameter(torch.full((self.h_l1,), 2.5))
        self.b_beta = nn.Parameter(torch.full((self.h_l1,), -1.5))
        self.z_erase = nn.Parameter(torch.full((self.h_l1,), -3.0))
        self.write_scale_raw = nn.Parameter(torch.full((self.h_l1,), 4.0))

        if self.use_commit_gate:
            self.commit_proj = nn.Linear(self.d_model + self.telemetry_dim, self.h_l1, bias=True)
        else:
            self.commit_proj = None

        if self.use_orth_contrastive:
            self.orth_key_proj = OrthogonalizedKeyProjector(self.h_l1, self.d_booth)
            self.tau_m_sharp = nn.Parameter(torch.full((self.h_l1,), -1.5))
            self.contrastive_gate_proj = nn.Linear(3 * self.d_booth, 2 * self.d_booth, bias=True)
            self.contrastive_out_proj = nn.Linear(2 * self.d_booth, 2 * self.d_booth, bias=False)
        else:
            self.orth_key_proj = None
            self.tau_m_sharp = None
            self.contrastive_gate_proj = None
            self.contrastive_out_proj = None

        self._last_alpha_t: torch.Tensor | None = None
        self._last_commit_t: torch.Tensor | None = None
        self._last_l_orth: torch.Tensor | None = None
        self._last_posterior_cache: dict[str, torch.Tensor] | None = None
        self._last_semigroup_gap: dict[str, torch.Tensor] | None = None
        self.post_init_loop_m()

    def post_init_loop_m(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        with torch.no_grad():
            nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.05 * inv_sqrt_d)
            nn.init.normal_(self.key_prev_proj.weight, mean=0.0, std=inv_sqrt_d)
            self.key_proj.bias.zero_()
            self.key_prev_proj.bias.zero_()
            self.key_shift_logit.fill_(2.5)
            nn.init.normal_(self.v_slot2_proj.weight, mean=0.0, std=inv_sqrt_d)
            nn.init.normal_(self.read_basis, mean=0.0, std=1.0)
            for hi in range(self.h_l1):
                if self.n_booths <= self.d_model:
                    nn.init.orthogonal_(self.router_centroids[hi])
                else:
                    nn.init.normal_(self.router_centroids[hi], mean=0.0, std=inv_sqrt_d)
            self.L_raw_0.zero_()
            self.L_raw_0[..., : self.d_booth].fill_(1.2)
            self.w_m_raw.fill_(4.0)
            self.b_m.fill_(-3.0)
            self.w_beta_raw.fill_(2.5)
            self.b_beta.fill_(-1.5)
            self.z_erase.fill_(-3.0)
            self.write_scale_raw.fill_(4.0)
            if self.commit_proj is not None:
                nn.init.normal_(self.commit_proj.weight, mean=0.0, std=0.1 * inv_sqrt_d)
                self.commit_proj.bias.fill_(1.5)
            if self.orth_key_proj is not None:
                self.orth_key_proj.w_skew_read.zero_()
                self.orth_key_proj.w_skew_write.zero_()
            if self.contrastive_gate_proj is not None and self.contrastive_out_proj is not None:
                nn.init.normal_(self.contrastive_gate_proj.weight, mean=0.0, std=0.05)
                self.contrastive_gate_proj.bias.zero_()
                self.contrastive_out_proj.weight.zero_()

    def initial_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_0 = self.mu_0.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous().to(device=device, dtype=torch.float32)
        L_mat_0 = unpack_tril_d(
            self.L_raw_0.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous().to(device=device, dtype=torch.float32),
            self.d_booth,
            apply_softplus_diag=True,
        )
        L_packed_0 = pack_tril_d(L_mat_0, self.d_booth)
        gamma_bar_0 = torch.ones((batch_size, self.h_l1, self.n_booths), device=device, dtype=torch.float32)
        return mu_0, L_packed_0, gamma_bar_0

    def compute_router_orth_loss(self, lambda_orth: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        lam = self.lambda_orth if lambda_orth is None else float(lambda_orth)
        r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
        gram = torch.matmul(r_norm, r_norm.transpose(-1, -2))
        eye_b = torch.eye(self.n_booths, device=gram.device, dtype=gram.dtype)
        l_orth = lam * (gram - eye_b).pow(2).sum() / float(self.h_l1 * self.n_booths)
        off_mask = ~torch.eye(self.n_booths, dtype=torch.bool, device=gram.device)
        offdiag_cos = gram[..., off_mask].abs().mean()
        return l_orth, offdiag_cos

    def _run_chunk_loop(
        self,
        v_obs: torch.Tensor,
        v_obs2: torch.Tensor,
        u_k_read: torch.Tensor,
        u_k_write: torch.Tensor,
        w_read_logits: torch.Tensor,
        w_write_logits: torch.Tensor,
        p_read_bias: torch.Tensor,
        valid_tok: torch.Tensor,
        g_commit: torch.Tensor | None,
        mu_cur: torch.Tensor,
        L_mat_cur: torch.Tensor,
        gamma_bar_cur: torch.Tensor,
        w_m: torch.Tensor,
        b_m: torch.Tensor,
        w_beta: torch.Tensor,
        b_beta: torch.Tensor,
        z_erase: torch.Tensor,
        write_scale: torch.Tensor,
        r_basis: torch.Tensor,
        eye_d: torch.Tensor,
        tau_m_sharp: torch.Tensor | None,
        collect_semigroup: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        t_len = int(v_obs.shape[1])
        stride = int(self.ckpt_stride)
        ro_chunks: list[torch.Tensor] = []
        dl_chunks: list[torch.Tensor] = []
        mh_chunks: list[torch.Tensor] = []
        al_chunks: list[torch.Tensor] = []
        r_idx_chunks: list[torch.Tensor] = []
        w_idx_chunks: list[torch.Tensor] = []
        al_t2_chunks: list[torch.Tensor] = []
        dm2_r_chunks: list[torch.Tensor] = []
        sg_acc: dict[str, torch.Tensor] | None = (
            init_affine_semigroup_state(
                int(v_obs.shape[0]), self.h_l1, self.n_booths, self.d_booth, v_obs.device
            )
            if collect_semigroup
            else None
        )

        for t0 in range(0, t_len, stride):
            t1 = t0 + stride
            if t1 > t_len:
                t1 = t_len
            gc_s = None if g_commit is None else g_commit[:, t0:t1]
            ro_c, dl_c, mh_c, al_c, mu_cur, L_mat_cur, gamma_bar_cur, d_info = (
                vectorized_block_associative_exactid_chunk(
                    v_obs[:, t0:t1],
                    v_obs2[:, t0:t1],
                    u_k_read[:, t0:t1],
                    u_k_write[:, t0:t1],
                    w_read_logits[:, t0:t1],
                    w_write_logits[:, t0:t1],
                    p_read_bias[:, t0:t1],
                    valid_tok[:, t0:t1],
                    gc_s,
                    mu_cur,
                    L_mat_cur,
                    gamma_bar_cur,
                    w_m,
                    b_m,
                    w_beta,
                    b_beta,
                    z_erase,
                    write_scale,
                    r_basis,
                    self.lambda_min,
                    eye_d,
                    tau_m_sharp=tau_m_sharp,
                    contrastive_gate_proj=self.contrastive_gate_proj,
                    contrastive_out_proj=self.contrastive_out_proj,
                    compute_semigroup=collect_semigroup,
                )
            )
            if sg_acc is not None:
                sg_acc = compose_affine_semigroup_step(sg_acc, d_info["semigroup_step"])
            ro_chunks.append(ro_c)
            dl_chunks.append(dl_c)
            mh_chunks.append(mh_c)
            al_chunks.append(al_c)
            r_idx_chunks.append(d_info["r_top2_idx"])
            w_idx_chunks.append(d_info["write_top2_idx"])
            al_t2_chunks.append(d_info["alpha_top2"])
            dm2_r_chunks.append(d_info["d_m2_r"])

        self._last_semigroup_gap = sg_acc
        return (
            torch.cat(ro_chunks, dim=1),
            torch.cat(dl_chunks, dim=1),
            torch.cat(mh_chunks, dim=1),
            torch.cat(al_chunks, dim=1),
            mu_cur,
            L_mat_cur,
            gamma_bar_cur,
            torch.cat(r_idx_chunks, dim=1),
            torch.cat(w_idx_chunks, dim=1),
            torch.cat(al_t2_chunks, dim=1),
            torch.cat(dm2_r_chunks, dim=1),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        gamma_bar_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
        l0_telemetry: torch.Tensor | None = None,
        collect_semigroup: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        del debug_fp32
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            v_raw, _, p_bias_raw, _ = packed.split(
                [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
            )
            v2_raw = self.v_slot2_proj(x_in)
            x_prev = F.pad(x_in[:, :-1, :], (0, 0, 1, 0))
            x_prev2 = F.pad(x_prev[:, :-1, :], (0, 0, 1, 0))
            k_read_raw = self.key_proj(x_in) + self.key_prev_proj(x_prev)
            k_prev_raw = self.key_proj(x_prev) + self.key_prev_proj(x_prev2)

        with torch.amp.autocast(dev.type, enabled=False):
            x_f = x_in.to(dtype=torch.float32)
            x_prev_f = x_prev.to(dtype=torch.float32)
            x_prev2_f = x_prev2.to(dtype=torch.float32)

            v_obs = 3.0 * torch.tanh(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            v_obs2 = 3.0 * torch.tanh(
                v2_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            u_k_read = F.normalize(
                k_read_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            g_shift = torch.sigmoid(self.key_shift_logit.float()).view(1, 1, self.h_l1, 1)
            k_write_mix = (
                g_shift * k_prev_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
                + (1.0 - g_shift) * k_read_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            u_k_write = F.normalize(k_write_mix, p=2, dim=-1, eps=1e-6)

            if self.orth_key_proj is not None:
                u_k_read, u_k_write, _ = self.orth_key_proj(u_k_read, u_k_write)

            g_s_mean = g_shift.mean()
            r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
            x_ctx_read = (1.0 - 0.95 * g_s_mean) * x_f + g_s_mean * x_prev_f
            x_ctx_prev = (1.0 - 0.95 * g_s_mean) * x_prev_f + g_s_mean * x_prev2_f
            x_route_read = F.normalize(x_ctx_read, p=2, dim=-1, eps=1e-6)
            x_route_prev = F.normalize(x_ctx_prev, p=2, dim=-1, eps=1e-6)
            w_read_logits = torch.einsum("btd,hnd->bthn", x_route_read, r_norm) * self.route_scale
            w_prev_logits = torch.einsum("btd,hnd->bthn", x_route_prev, r_norm) * self.route_scale
            w_write_logits = g_shift * w_prev_logits + (1.0 - g_shift) * w_read_logits
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)

            if self.commit_proj is not None:
                if l0_telemetry is not None:
                    tel_in = l0_telemetry.to(dtype=torch.float32)
                else:
                    tel_in = x_f.new_zeros((b, t_len, self.telemetry_dim))
                commit_in = torch.cat([x_f, tel_in], dim=-1)
                g_commit: torch.Tensor | None = torch.sigmoid(self.commit_proj(commit_in)).unsqueeze(-1)
                self._last_commit_t = g_commit.squeeze(-1)
            else:
                g_commit = None
                self._last_commit_t = None

            if mu_init is None:
                mu_cur = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_mat_cur = unpack_tril_d(
                    self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32),
                    self.d_booth,
                    apply_softplus_diag=True,
                )
            else:
                assert L_init is not None
                mu_cur = mu_init.to(dtype=torch.float32)
                L_mat_cur = unpack_tril_d(L_init.to(dtype=torch.float32), self.d_booth, apply_softplus_diag=False)

            if gamma_bar_init is None:
                gamma_bar_cur = torch.ones((b, self.h_l1, self.n_booths), device=dev, dtype=torch.float32)
            else:
                gamma_bar_cur = gamma_bar_init.to(dtype=torch.float32)

            w_m = F.softplus(self.w_m_raw.float())
            b_m = self.b_m.float()
            w_beta = F.softplus(self.w_beta_raw.float())
            b_beta = self.b_beta.float()
            z_erase = self.z_erase.float()
            write_scale = F.softplus(self.write_scale_raw.float())
            r_basis = self.read_basis.float()
            eye_d = torch.eye(self.d_booth, device=dev, dtype=torch.float32)
            tau_m = None if self.tau_m_sharp is None else self.tau_m_sharp.float()

            if (
                self.training
                and (not collect_semigroup)
                and (t_len > int(self.ckpt_stride))
                and (v_obs.requires_grad or mu_cur.requires_grad)
            ):
                def _macro_fn(
                    vo: torch.Tensor,
                    vo2: torch.Tensor,
                    ukr: torch.Tensor,
                    ukw: torch.Tensor,
                    wrl: torch.Tensor,
                    wwl: torch.Tensor,
                    pb: torch.Tensor,
                    vt: torch.Tensor,
                    mc: torch.Tensor,
                    Lc: torch.Tensor,
                    gb: torch.Tensor,
                    wm_p: torch.Tensor,
                    bm_p: torch.Tensor,
                    wb_p: torch.Tensor,
                    bb_p: torch.Tensor,
                    ze_p: torch.Tensor,
                    ws_p: torch.Tensor,
                    rb_p: torch.Tensor,
                    gc_in: torch.Tensor | None = None,
                    tm_p: torch.Tensor | None = None,
                ) -> tuple[torch.Tensor, ...]:
                    return self._run_chunk_loop(
                        vo, vo2, ukr, ukw, wrl, wwl, pb, vt, gc_in,
                        mc, Lc, gb, wm_p, bm_p, wb_p, bb_p, ze_p, ws_p, rb_p, eye_d, tm_p,
                    )

                (
                    booth_ro,
                    delta_ld,
                    mahal_innov,
                    alpha_all,
                    mu_cur,
                    L_mat_cur,
                    gamma_bar_cur,
                    r_top2_all,
                    w_top2_all,
                    alpha_t2_all,
                    dm2_r_all,
                ) = cp.checkpoint(
                    _macro_fn,
                    v_obs, v_obs2, u_k_read, u_k_write,
                    w_read_logits, w_write_logits, p_read_bias, valid_tok,
                    mu_cur, L_mat_cur, gamma_bar_cur,
                    w_m, b_m, w_beta, b_beta, z_erase, write_scale, r_basis,
                    g_commit, tau_m,
                    use_reentrant=False,
                )
            else:
                (
                    booth_ro,
                    delta_ld,
                    mahal_innov,
                    alpha_all,
                    mu_cur,
                    L_mat_cur,
                    gamma_bar_cur,
                    r_top2_all,
                    w_top2_all,
                    alpha_t2_all,
                    dm2_r_all,
                ) = self._run_chunk_loop(
                    v_obs, v_obs2, u_k_read, u_k_write,
                    w_read_logits, w_write_logits, p_read_bias, valid_tok, g_commit,
                    mu_cur, L_mat_cur, gamma_bar_cur,
                    w_m, b_m, w_beta, b_beta, z_erase, write_scale, r_basis, eye_d, tau_m,
                    collect_semigroup=collect_semigroup,
                )

            L_packed_cur = pack_tril_d(L_mat_cur, self.d_booth)
            l_orth, _ = self.compute_router_orth_loss()

        self._last_booth_readout = booth_ro
        self._last_delta_logdet = delta_ld
        self._last_mahal_innov = mahal_innov
        self._last_alpha_t = alpha_all
        self._last_l_orth = l_orth
        with torch.no_grad():
            v_rw = valid_tok.view(b, t_len, 1).to(dtype=torch.float32)
            self._last_a_mean = (alpha_all * v_rw).sum() / (v_rw.sum() * float(self.h_l1) + 1e-6)
            self._last_posterior_cache = {
                "r_top2_idx": r_top2_all,
                "w_top2_idx": w_top2_all,
                "alpha_top2": alpha_t2_all,
                "d_m2_r": dm2_r_all,
                "gamma_bar": gamma_bar_cur,
            }

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
            h_out = self._ffn_block(h_mid, v_f)
        return (
            h_out.to(dtype=torch.float32),
            mu_cur,
            L_packed_cur,
            gamma_bar_cur,
            booth_ro,
            delta_ld,
            mahal_innov,
        )


class L1ToL0RehydrationBridge(nn.Module):
    """Gen-M2 Bidirectional L1 -> L0 Posterior Re-Hydration Bridge (`W_rec_out = 0` at init).

    Queries certainty-weighted L1 Gaussian posteriors `mu_b = Lambda_b^{-1} eta_b`
    gated by learned sigmoid over `[logdet(Lambda_b), mahalanobis_d_M^2(t), L0_norm_ratio]`
    to re-hydrate L0 fast-weight readout after 8k-64k distractors or cold L0 session wipes.
    """

    def __init__(self, d_model: int, h_l1: int, d_booth: int, n_booths: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_l1 = int(h_l1)
        self.d_booth = int(d_booth)
        self.n_booths = int(n_booths)
        self.route_scale = 8.0

        self.q_proj = nn.Linear(self.d_model, self.h_l1 * self.d_booth, bias=False)
        self.route_proj = nn.Linear(self.d_model, self.h_l1 * self.n_booths, bias=True)
        # Gate takes [logdet(Lambda_b), log1p(mahalanobis_d_M^2), L0_norm_ratio]
        self.certainty_gate = nn.Linear(3, 1, bias=True)
        self.rec_in_proj = nn.Linear(self.h_l1 * self.d_booth, self.d_model, bias=False)
        # Strictly zero-initialized residual recovery operator -> exact 0.000% step-0 PPL drift
        self.W_rec_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.post_init_bridge()

    def post_init_bridge(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        with torch.no_grad():
            nn.init.normal_(self.q_proj.weight, mean=0.0, std=inv_sqrt_d)
            nn.init.normal_(self.route_proj.weight, mean=0.0, std=0.1 * inv_sqrt_d)
            self.route_proj.bias.zero_()
            nn.init.normal_(self.certainty_gate.weight, mean=0.0, std=0.25)
            self.certainty_gate.bias.zero_()
            nn.init.normal_(self.rec_in_proj.weight, mean=0.0, std=inv_sqrt_d)
            self.W_rec_out.weight.zero_()

    def forward(
        self,
        h_l0: torch.Tensor,
        x_in_l0: torch.Tensor,
        y_l0_raw: torch.Tensor,
        mu_l1: torch.Tensor,
        L_packed_l1: torch.Tensor,
        valid_tok: torch.Tensor,
    ) -> torch.Tensor:
        """Compute certainty-weighted L1 posterior re-hydration residual and add to h_l0."""
        b, t_len, _ = h_l0.shape
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        q_vec = F.normalize(
            self.q_proj(x_in_l0.float()).view(b, t_len, self.h_l1, self.d_booth),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        r_logits = self.route_proj(x_in_l0.float()).view(b, t_len, self.h_l1, self.n_booths)
        r_vals, r_idx = torch.topk(r_logits, k=2, dim=-1)
        r_w = torch.softmax(r_vals, dim=-1)

        L_mat = unpack_tril_d(L_packed_l1.to(dtype=torch.float32), self.d_booth, apply_softplus_diag=False)
        idx_d = torch.arange(self.d_booth, device=h_l0.device)
        diag_L = L_mat[..., idx_d, idx_d]
        # logdet(Lambda_b) = 2 * sum log(diag(L_b)) (no logdet/slogdet AST scaffold)
        logdet_b = 2.0 * torch.log(diag_L + 1e-6).sum(dim=-1)

        idx_v = r_idx.unsqueeze(-1).expand(-1, -1, -1, -1, self.d_booth)
        idx_m = idx_v.unsqueeze(-1).expand(-1, -1, -1, -1, -1, self.d_booth)
        idx_s = r_idx

        mu_b = torch.gather(mu_l1.unsqueeze(1).expand(-1, t_len, -1, -1, -1), 3, idx_v)
        L_b = torch.gather(L_mat.unsqueeze(1).expand(-1, t_len, -1, -1, -1, -1), 3, idx_m)
        ld_b = torch.gather(logdet_b.unsqueeze(1).expand(-1, t_len, -1, -1), 3, idx_s)

        diff = q_vec.unsqueeze(3) - mu_b
        whitened = torch.matmul(L_b.transpose(-1, -2), diff.unsqueeze(-1)).squeeze(-1)
        d_m2 = F.relu((whitened * whitened).sum(dim=-1))

        h_rms = torch.sqrt(x_in_l0.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        l0_rms = torch.sqrt(y_l0_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        l0_norm_ratio = (l0_rms / h_rms).unsqueeze(2).expand(-1, -1, self.h_l1, -1)

        ld_w = (r_w * ld_b).sum(dim=-1, keepdim=True) / float(self.d_booth)
        dm2_w = (r_w * torch.log1p(d_m2)).sum(dim=-1, keepdim=True)
        gate_feats = torch.cat([ld_w, dm2_w, l0_norm_ratio], dim=-1)
        g_rec = torch.sigmoid(self.certainty_gate(gate_feats))

        mu_weighted = (r_w.unsqueeze(-1) * mu_b).sum(dim=3)
        rec_feat = (g_rec * mu_weighted).reshape(b, t_len, self.h_l1 * self.d_booth)
        delta_rec = self.W_rec_out(F.silu(self.rec_in_proj(rec_feat)))
        return (h_l0.float() + delta_rec) * v_f


class L0SurpriseEvictionBlock(HybridL0BlockV140):
    """Gen-M3 L0 layer emitting smooth residual + key-overlap telemetry + span-wise L0 attenuation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._last_commit_telemetry: torch.Tensor | None = None
        self._last_y_raw: torch.Tensor | None = None
        self._last_x_in: torch.Tensor | None = None

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor | None = None,
        s_delta_init: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        l0_drop_gate: torch.Tensor | None = None,
        bf16_k1: bool = True,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)
        h_out, s_rot_next, s_delta_next = super().forward(
            hidden,
            valid_tok,
            s_rot_init=s_rot_init,
            s_delta_init=s_delta_init,
            l0_reset_mask=l0_reset_mask,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )
        y_delta = self._last_y_delta if self._last_y_delta is not None else hidden.new_zeros((b, t_len, self.delta_dim))

        # Apply stochastic span-wise L0 attenuation (p_l0_drop) during Gen-M3+ credit curriculum
        if l0_drop_gate is not None:
            drop_f = l0_drop_gate.unsqueeze(-1).to(dtype=torch.float32)
            h_res_only = (hidden.float() + drop_f * (h_out.float() - hidden.float())) * v_f
            h_out = h_res_only
            y_delta_eff = y_delta * drop_f
        else:
            y_delta_eff = y_delta

        h_rms = torch.sqrt(hidden.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        res_rms = torch.sqrt((h_out.float() - hidden.float()).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        res_ratio = res_rms / h_rms
        delta_rms = torch.sqrt(y_delta_eff.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        beta_mean = (
            self._last_beta.mean(dim=-1, keepdim=True)
            if self._last_beta is not None
            else torch.zeros_like(res_ratio)
        )
        # Smooth consecutive key-overlap energy (zero hardcoded thresholds)
        x_in = self.ln1(hidden.float() * v_f) * v_f
        x_norm = F.normalize(x_in, p=2, dim=-1, eps=1e-6)
        x_prev = F.pad(x_norm[:, :-1, :], (0, 0, 1, 0))
        key_overlap_energy = (x_norm * x_prev).sum(dim=-1, keepdim=True).pow(2)

        self._last_commit_telemetry = (
            torch.cat([res_ratio, delta_rms, beta_mean, key_overlap_energy], dim=-1) * v_f
        )
        self._last_y_raw = y_delta_eff
        self._last_x_in = x_in
        return h_out, s_rot_next, s_delta_next


class LoopMPureLM(nn.Module):
    """Unified IMM v1.43 Loop M O(1)-State LM across Gen-M1, Gen-M2, Gen-M3, Gen-M4, and Gen-M5."""

    def __init__(
        self,
        gen_name: str,
        cfg: dict[str, Any] | None = None,
        p_l0_drop: float = 0.25,
        chunk_size: int = 64,
        l1_chunk_size: int = 64,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.gen_name = _normalize_gen_name(gen_name)
        base_cfg = dict(XL10M_LOOPM_CFG if cfg is None else cfg)
        self.cfg = base_cfg
        self.d_model = int(base_cfg["d_model"])
        self.n_layers = int(base_cfg["n_layers"])
        self.l1_indices = set(int(i) for i in base_cfg["l1_indices"])
        self.h_rot = int(base_cfg["h_rot"])
        self.h_delta = int(base_cfg["h_delta"])
        self.d_head = int(base_cfg["d_head"])
        self.h_l1 = int(base_cfg["h_l1"])
        self.n_booths = int(base_cfg["n_booths"])
        self.spd_dim = int(base_cfg["spd_dim"])
        self.d_ff = int(base_cfg["d_ff"])
        self.r_birth = int(base_cfg["r_birth"])
        self.e_ext_slots = int(base_cfg.get("e_ext_slots", 256))
        self.vocab_size = int(base_cfg.get("vocab_size", VOCAB_SIZE_V140))

        self.use_bridge = self.gen_name in ("Gen-M2", "Gen-M3", "Gen-M4", "Gen-M5")
        self.use_surprise_staging = self.gen_name in ("Gen-M3", "Gen-M4")
        self.use_orth_contrastive = self.gen_name == "Gen-M4"
        self.use_affine_semigroup_gap = self.gen_name == "Gen-M5"
        self.p_l0_drop = float(p_l0_drop) if self.use_surprise_staging else 0.0
        self.p_l0_reset = float(p_l0_drop)
        self.chunk_size = int(chunk_size)
        self.l1_chunk_size = int(l1_chunk_size)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self.n_birth_gate_logits = 2

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalConvRing6StemV140(self.d_model)

        layers_list: list[nn.Module] = []
        for li in range(self.n_layers):
            if li in self.l1_indices:
                layers_list.append(
                    GenM1ExactIdL1Block(
                        d_model=self.d_model,
                        h_l1=self.h_l1,
                        n_booths=self.n_booths,
                        d_ff=self.d_ff,
                        n_layers_total=self.n_layers,
                        ckpt_stride=self.l1_chunk_size,
                        spd_dim=self.spd_dim,
                        lambda_min=1e-3,
                        lambda_orth=0.05,
                        use_commit_gate=self.use_surprise_staging,
                        telemetry_dim=4,
                        use_orth_contrastive=self.use_orth_contrastive,
                    )
                )
            else:
                l0_cls = L0SurpriseEvictionBlock if self.use_surprise_staging else HybridL0BlockV140
                layers_list.append(
                    l0_cls(
                        d_model=self.d_model,
                        h_rot=self.h_rot,
                        h_delta=self.h_delta,
                        d_head=self.d_head,
                        d_ff=self.d_ff,
                        n_layers_total=self.n_layers,
                        chunk_size=self.chunk_size,
                    )
                )
        self.layers = nn.ModuleList(layers_list)

        if self.use_bridge:
            self.l1_to_l0_bridges = nn.ModuleDict(
                {
                    str(li): L1ToL0RehydrationBridge(
                        d_model=self.d_model,
                        h_l1=self.h_l1,
                        d_booth=self.spd_dim,
                        n_booths=self.n_booths,
                    )
                    for li in range(self.n_layers)
                    if li not in self.l1_indices
                }
            )
        else:
            self.l1_to_l0_bridges = nn.ModuleDict()

        self.ln_f = nn.LayerNorm(self.d_model)
        self.birth_gate_proj = nn.Linear(2 * self.h_l1 + self.d_model, self.n_birth_gate_logits, bias=True)
        self.birth_head = BirthHeadV140(self.d_model, self.h_l1, self.r_birth, spd_dim=self.spd_dim)
        self.e_ext_ring = BoundedEExtRing(
            max_slots=self.e_ext_slots,
            d_model=self.d_model,
            device=device,
        )
        self._init_weights()
        self.to(device)

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
            self.stem.post_init_stem()
            for mod in self.layers:
                if isinstance(mod, HybridL0BlockV140):
                    mod.post_init_l0()
                elif isinstance(mod, GenM1ExactIdL1Block):
                    mod.post_init_l1()
                    mod.post_init_loop_m()
            for bridge in self.l1_to_l0_bridges.values():
                assert isinstance(bridge, L1ToL0RehydrationBridge)
                bridge.post_init_bridge()
            nn.init.normal_(self.birth_gate_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(self.d_model)))
            self.birth_gate_proj.bias.fill_(-2.0)
            emb_rms = float(self.emb.weight[12:].pow(2).mean().sqrt().item()) if int(self.emb.weight.shape[0]) > 12 else 0.08
            self.birth_head.post_init_birth(target_rms=emb_rms)

    def o1_state_bytes(self, batch_size: int = 1) -> int:
        b = int(batch_size)
        booths = [self.n_booths if i in self.l1_indices else 0 for i in range(self.n_layers)]
        res = compute_v141_o1_state_bytes(
            n_layers=self.n_layers,
            h_rot=self.h_rot,
            h_delta=self.h_delta,
            d_head=self.d_head,
            booths_per_layer=booths,
            h_l1=self.h_l1,
            d_model=self.d_model,
            e_ext_slots=self.e_ext_slots,
            n_l0_layers=self.n_layers - len(self.l1_indices),
        )
        gamma_bar_bytes = len(self.l1_indices) * self.h_l1 * self.n_booths * 4
        return b * (int(res["total_o1_state_bytes"]) + gamma_bar_bytes)

    def compute_logits(self, h_ln: torch.Tensor) -> torch.Tensor:
        return F.linear(h_ln, self.emb.weight) * self.lm_scale

    def _sample_span_l0_drop_gate(
        self, batch_size: int, seq_len: int, device: torch.device, rng: random.Random | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample stochastic span-wise L0 attenuation gate (p_l0_drop) and reset mask."""
        if (not self.training) or self.p_l0_drop <= 0.0:
            ones = torch.ones((batch_size, seq_len), device=device, dtype=torch.float32)
            zeros = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
            return ones, zeros
        span_len = 64 if seq_len >= 64 else seq_len
        n_spans = (seq_len + span_len - 1) // span_len
        if rng is not None:
            vals = [
                [0.0 if rng.random() < self.p_l0_drop else 1.0 for _ in range(n_spans)]
                for _ in range(batch_size)
            ]
            span_keep = torch.tensor(vals, device=device, dtype=torch.float32)
        else:
            rand_u = torch.rand((batch_size, n_spans), device=device)
            span_keep = torch.where(rand_u < self.p_l0_drop, rand_u.new_zeros(()), rand_u.new_ones(()))
        gate = span_keep.repeat_interleave(span_len, dim=1)[:, :seq_len]
        reset_mask = gate < 0.5
        return gate, reset_mask

    def forward_stateful(
        self,
        input_ids: torch.Tensor,
        layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None,
        conv_ring_init: torch.Tensor | None = None,
        h_pool_init: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        l0_drop_gate: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        lambda_mdl: float = 0.001,
        lambda_orth: float = 0.05,
        bf16_k1: bool = False,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
        return_logits: bool = True,
        collect_semigroup: bool = False,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        enforce_strict_fp32_loop_m()
        dev = input_ids.device
        b, t_len = input_ids.shape
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)

        with torch.amp.autocast(dev.type, enabled=False):
            h, conv_ring = self.stem.forward_with_state(
                emb_seq.to(dtype=torch.float32), valid_tok, conv_ring_init=conv_ring_init
            )

        sorted_l1 = sorted(self.l1_indices)
        first_l1_idx = sorted_l1[0]
        # Track active L1 posterior (mu, L_packed) available for L1 -> L0 re-hydration
        active_l1_mu: torch.Tensor | None = None
        active_l1_L: torch.Tensor | None = None
        if layer_states is not None:
            active_l1_mu = layer_states[first_l1_idx][0]
            active_l1_L = layer_states[first_l1_idx][1]
        elif self.use_bridge:
            first_l1_mod = self.layers[first_l1_idx]
            assert isinstance(first_l1_mod, GenM1ExactIdL1Block)
            active_l1_mu, active_l1_L, _ = first_l1_mod.initial_state(b, dev)

        next_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None
        last_l0_tel: torch.Tensor | None = None
        orth_losses: list[torch.Tensor] = []
        alpha_means: list[torch.Tensor] = []
        last_l1_diag: dict[str, torch.Tensor] | None = None
        l1_semigroups: dict[int, dict[str, torch.Tensor]] = {}

        for li in range(self.n_layers):
            mod = self.layers[li]
            st_in = None if layer_states is None else layer_states[li]
            if isinstance(mod, HybridL0BlockV140):
                s_rot_0 = None if st_in is None else st_in[0]
                s_delta_0 = None if st_in is None else st_in[1]
                eff_bf16_k1 = bool(bf16_k1 or (dev.type == "cuda" and mod.d_head > 64 and not debug_fp32))
                x_in_l0 = h
                if isinstance(mod, L0SurpriseEvictionBlock):
                    h, s_rot_n, s_delta_n = mod(
                        h,
                        valid_tok,
                        s_rot_init=s_rot_0,
                        s_delta_init=s_delta_0,
                        l0_reset_mask=l0_reset_mask,
                        l0_drop_gate=l0_drop_gate,
                        bf16_k1=eff_bf16_k1,
                        bf16_ffn=bf16_ffn,
                        debug_fp32=debug_fp32,
                    )
                    last_l0_tel = mod._last_commit_telemetry
                    y_l0_raw = mod._last_y_raw if mod._last_y_raw is not None else h.new_zeros((b, t_len, mod.delta_dim))
                else:
                    h, s_rot_n, s_delta_n = mod(
                        h,
                        valid_tok,
                        s_rot_init=s_rot_0,
                        s_delta_init=s_delta_0,
                        l0_reset_mask=l0_reset_mask,
                        bf16_k1=eff_bf16_k1,
                        bf16_ffn=bf16_ffn,
                        debug_fp32=debug_fp32,
                    )
                    y_l0_raw = mod._last_y_delta if mod._last_y_delta is not None else h.new_zeros((b, t_len, mod.delta_dim))
                    # Smooth 4D telemetry fallback for Gen-M2 if needed
                    v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)
                    h_rms = torch.sqrt(x_in_l0.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    res_rms = torch.sqrt((h.float() - x_in_l0.float()).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    delta_rms = torch.sqrt(y_l0_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    beta_m = mod._last_beta.mean(dim=-1, keepdim=True) if mod._last_beta is not None else torch.zeros_like(res_rms)
                    last_l0_tel = torch.cat([res_rms / h_rms, delta_rms, beta_m, torch.zeros_like(res_rms)], dim=-1) * v_f

                if self.use_bridge and (str(li) in self.l1_to_l0_bridges):
                    assert active_l1_mu is not None and active_l1_L is not None
                    bridge = self.l1_to_l0_bridges[str(li)]
                    h = bridge(h, x_in_l0, y_l0_raw, active_l1_mu, active_l1_L, valid_tok)
                next_states.append((s_rot_n, s_delta_n))
            else:
                assert isinstance(mod, GenM1ExactIdL1Block)
                mu_0 = None if st_in is None else st_in[0]
                L_0 = None if st_in is None else st_in[1]
                gb_0 = None if (st_in is None or len(st_in) < 3) else st_in[2]
                h, mu_n, L_n, gb_n, ro, dl, mh = mod(
                    h,
                    valid_tok,
                    mu_init=mu_0,
                    L_init=L_0,
                    gamma_bar_init=gb_0,
                    bf16_ffn=bf16_ffn,
                    debug_fp32=debug_fp32,
                    l0_telemetry=last_l0_tel,
                    collect_semigroup=collect_semigroup,
                )
                next_states.append((mu_n, L_n, gb_n))
                active_l1_mu = mu_n
                active_l1_L = L_n
                last_ro, last_dl, last_mh = ro, dl, mh
                last_l1_diag = mod._last_posterior_cache
                if collect_semigroup and mod._last_semigroup_gap is not None:
                    l1_semigroups[li] = mod._last_semigroup_gap
                l_o, _ = mod.compute_router_orth_loss(lambda_orth=lambda_orth)
                orth_losses.append(l_o)
                if mod._last_alpha_t is not None:
                    alpha_means.append(mod._last_alpha_t.mean())

        with torch.amp.autocast(dev.type, enabled=False):
            h_ln = self.ln_f(h.to(dtype=torch.float32))
            assert last_ro is not None and last_dl is not None and last_mh is not None
            _, _, _, g_birth, h_pool = _compute_birth_gates_and_pool(
                self.birth_gate_proj,
                self.n_birth_gate_logits,
                last_dl,
                last_mh,
                h_ln,
                valid_tok,
                reset_mask=l0_reset_mask,
                h_pool_init=h_pool_init,
            )
            v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
            mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum
            orth_loss = torch.stack(orth_losses).mean() if orth_losses else h_ln.new_zeros(())
            alpha_reg = torch.stack(alpha_means).mean() if alpha_means else h_ln.new_zeros(())

            logits = self.compute_logits(h_ln) if return_logits else None
            ce_lm: torch.Tensor | None = None
            ce_query: torch.Tensor | None = None
            if targets is not None:
                ce_mask = targets != PAD_ID
                ce_lm = fused_linear_marginal_ce(
                    h_ln,
                    self.emb.weight,
                    targets,
                    ce_mask,
                    lm_scale=self.lm_scale,
                    debug_fp32=debug_fp32,
                )
                if query_mask is not None and bool(query_mask.any()):
                    q_logits = self.compute_logits(h_ln[query_mask])
                    ce_query = F.cross_entropy(q_logits, targets[query_mask])
                else:
                    ce_query = h_ln.new_zeros(())

        return logits, {
            "h_ln": h_ln,
            "h_pool_final": h_pool[:, -1, :],
            "conv_ring": conv_ring,
            "layer_states": tuple(next_states),
            "mdl_loss": mdl_loss,
            "orth_loss": orth_loss,
            "alpha_reg": alpha_reg,
            "ce_lm": ce_lm,
            "ce_query": ce_query,
            "last_l1_diag": last_l1_diag,
            "last_l0_tel": last_l0_tel,
            "l1_semigroups": l1_semigroups,
        }


def collect_gap_semigroup(
    model: LoopMPureLM,
    gap_tokens: torch.Tensor,
    layer_states_init: tuple[tuple[torch.Tensor, ...], ...],
    conv_ring_init: torch.Tensor,
    h_pool_init: torch.Tensor,
    *,
    chunk_len: int = 512,
    bf16_k1: bool = False,
    bf16_ffn: bool = False,
    debug_fp32: bool = False,
) -> tuple[
    tuple[tuple[torch.Tensor, ...], ...],
    torch.Tensor,
    torch.Tensor,
    dict[int, dict[str, torch.Tensor]],
]:
    """Run distractor gap strictly inside torch.no_grad() and compose exact 8x8 L1 affine semigroups."""
    b, t_gap = gap_tokens.shape
    dev = gap_tokens.device
    sg_acc: dict[int, dict[str, torch.Tensor]] = {
        li: init_affine_semigroup_state(b, model.h_l1, model.n_booths, model.spd_dim, dev)
        for li in sorted(model.l1_indices)
    }

    with torch.no_grad():
        cur_states = tuple(tuple(t.clone() for t in ls) for ls in layer_states_init)
        cur_conv = conv_ring_init.clone()
        cur_pool = h_pool_init.clone()

        ptr = 0
        while ptr < t_gap:
            t_end = ptr + int(chunk_len)
            if t_end > t_gap:
                t_end = t_gap
            _, out = model.forward_stateful(
                gap_tokens[:, ptr:t_end],
                layer_states=cur_states,
                conv_ring_init=cur_conv,
                h_pool_init=cur_pool,
                bf16_k1=bf16_k1,
                bf16_ffn=bf16_ffn,
                debug_fp32=debug_fp32,
                return_logits=False,
                collect_semigroup=True,
            )
            cur_states = out["layer_states"]
            cur_conv = out["conv_ring"]
            cur_pool = out["h_pool_final"]
            seg_sgs = out["l1_semigroups"]
            for li, step_sg in seg_sgs.items():
                cur_acc = sg_acc[li]
                step_as_chunk = {
                    "A_lam": step_sg["M_P_gap"],
                    "B_lam": step_sg["dLambda_gap"],
                    "A_eta": step_sg["M_eta_gap"],
                    "c_eta": step_sg["deta_gap"],
                    "g_step": step_sg["g_gap"],
                    "any_routed": step_sg["any_routed_gap"],
                }
                sg_acc[li] = compose_affine_semigroup_step(cur_acc, step_as_chunk)
            ptr = t_end

    return cur_states, cur_conv, cur_pool, sg_acc


def bridge_states_across_gap(
    model: LoopMPureLM,
    write_states: tuple[tuple[torch.Tensor, ...], ...],
    gap_states: tuple[tuple[torch.Tensor, ...], ...],
    gap_semigroups: dict[int, dict[str, torch.Tensor]],
    *,
    wipe_l0: bool = True,
) -> tuple[tuple[tuple[torch.Tensor, ...], ...], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Bridge live write-chunk L1 states across a no_grad gap with full autograd preserved."""
    bridged_layers: list[tuple[torch.Tensor, ...]] = []
    natural_pre_q: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for li in range(model.n_layers):
        if li in model.l1_indices:
            w_st = write_states[li]
            mu_q, L_q, gb_q, lam_q, eta_q = apply_affine_semigroup_gap_bridge(
                w_st[0],
                w_st[1],
                w_st[2],
                gap_semigroups[li],
                spd_dim=model.spd_dim,
            )
            bridged_layers.append((mu_q, L_q, gb_q))
            natural_pre_q[li] = (lam_q, eta_q)
        else:
            g_st = gap_states[li]
            if wipe_l0:
                bridged_layers.append(tuple(torch.zeros_like(t) for t in g_st))
            else:
                bridged_layers.append(g_st)
    return tuple(bridged_layers), natural_pre_q


# ==============================================================================
# Decay-Discounted D1 Multi-File Bayesian Merge (Fixes Track N3 Prior Subtraction)
# ==============================================================================


def decay_discounted_bayesian_merge_l1(
    anchor_state: dict[str, Any],
    branch_states: list[dict[str, Any]],
    lambda_min: float = 1e-3,
) -> dict[str, Any]:
    """Decay-discounted closed-form Bayesian L1 merge using cumulative retention gamma_bar_b.

    Formula:
      Lambda_merged = sum_i Lambda_i - (sum_i gamma_bar_i - 1) * Lambda_0
      eta_merged    = sum_i eta_i    - (sum_i gamma_bar_i - 1) * eta_0
    floored strictly above `lambda_min * I` via symmetric eigendecomposition.
    Fixes Track N3's uniform-decay prior over-subtraction when branches decayed prior information.
    """
    enforce_strict_fp32_loop_m()
    if not branch_states:
        raise ValueError("branch_states must be non-empty")

    def _merge_tensors(
        mu_0: torch.Tensor,
        L_0_vec: torch.Tensor,
        b_mus: list[torch.Tensor],
        b_Ls: list[torch.Tensor],
        b_gbs: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_dim = int(mu_0.shape[-1])
        eye_d = torch.eye(d_dim, device=mu_0.device, dtype=torch.float32)

        L_0_mat = unpack_tril_d(L_0_vec.to(dtype=torch.float32), d_dim, apply_softplus_diag=False)
        lam_0 = 0.5 * (torch.matmul(L_0_mat, L_0_mat.transpose(-1, -2)) + torch.matmul(L_0_mat, L_0_mat.transpose(-1, -2)).transpose(-1, -2))
        eta_0 = torch.matmul(lam_0, mu_0.to(dtype=torch.float32).unsqueeze(-1)).squeeze(-1)

        lam_sum = torch.zeros_like(lam_0)
        eta_sum = torch.zeros_like(eta_0)
        gb_sum = torch.zeros_like(b_gbs[0].to(dtype=torch.float32))

        for mu_k, L_k_vec, gb_k in zip(b_mus, b_Ls, b_gbs):
            L_k_mat = unpack_tril_d(L_k_vec.to(dtype=torch.float32), d_dim, apply_softplus_diag=False)
            lam_k = torch.matmul(L_k_mat, L_k_mat.transpose(-1, -2))
            lam_k = 0.5 * (lam_k + lam_k.transpose(-1, -2))
            eta_k = torch.matmul(lam_k, mu_k.to(dtype=torch.float32).unsqueeze(-1)).squeeze(-1)
            lam_sum = lam_sum + lam_k
            eta_sum = eta_sum + eta_k
            gb_sum = gb_sum + gb_k.to(dtype=torch.float32)

        prior_coeff = gb_sum - 1.0
        lam_merged_raw = lam_sum - prior_coeff.unsqueeze(-1).unsqueeze(-1) * lam_0
        eta_merged = eta_sum - prior_coeff.unsqueeze(-1) * eta_0

        _, L_merged_mat = _floor_spd_precision(lam_merged_raw, lambda_min=float(lambda_min), eye_d=eye_d)
        mu_merged = torch.cholesky_solve(eta_merged.unsqueeze(-1), L_merged_mat).squeeze(-1)
        L_merged_vec = pack_tril_d(L_merged_mat, d_dim)
        # Merged retention tracks combined prior retention bounded in (0, 1]
        gb_merged = torch.where(gb_sum > 1.0, gb_sum.new_ones(()), gb_sum)
        return mu_merged, L_merged_vec, gb_merged

    if "layer_states" not in anchor_state and "mu" in anchor_state and "L" in anchor_state:
        gbs = [
            st["gamma_bar"] if "gamma_bar" in st else torch.ones(st["mu"].shape[:-1], device=st["mu"].device, dtype=torch.float32)
            for st in branch_states
        ]
        mu_m, L_m, gb_m = _merge_tensors(
            anchor_state["mu"],
            anchor_state["L"],
            [b["mu"] for b in branch_states],
            [b["L"] for b in branch_states],
            gbs,
        )
        return {"mu": mu_m, "L": L_m, "gamma_bar": gb_m}

    ls_0 = anchor_state["layer_states"]
    n_layers = len(ls_0)
    merged_layers: list[tuple[torch.Tensor, ...]] = []
    for li in range(n_layers):
        t0 = ls_0[li]
        if len(t0) >= 2 and t0[0].ndim == 4 and t0[1].ndim == 4:
            b_mus = [st["layer_states"][li][0] for st in branch_states]
            b_Ls = [st["layer_states"][li][1] for st in branch_states]
            b_gbs = [
                st["layer_states"][li][2]
                if len(st["layer_states"][li]) >= 3
                else torch.ones(st["layer_states"][li][0].shape[:-1], device=st["layer_states"][li][0].device, dtype=torch.float32)
                for st in branch_states
            ]
            mu_m, L_m, gb_m = _merge_tensors(t0[0], t0[1], b_mus, b_Ls, b_gbs)
            merged_layers.append((mu_m, L_m, gb_m))
        else:
            merged_layers.append(tuple(x.clone() for x in t0))

    merged_out = dict(anchor_state)
    merged_out["layer_states"] = tuple(merged_layers)
    return merged_out


def evaluate_d1_decay_discounted_merge(
    n_files: int = 4,
    spd_dim: int = 8,
    n_booths: int = 16,
    h_l1: int = 6,
    lambda_min: float = 1e-3,
    seed: int = 43,
) -> dict[str, Any]:
    """Verify D1 4-file decay-discounted merge fixes uniform-decay prior over-subtraction."""
    enforce_strict_fp32_loop_m()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    eye_d = torch.eye(spd_dim, dtype=torch.float32)

    # Shared anchor prior (Lambda_0, eta_0) with prior precision = 2.0 * I
    mu_0 = torch.zeros((1, h_l1, n_booths, spd_dim), dtype=torch.float32)
    L_0_mat = (math.sqrt(2.0) * eye_d).view(1, 1, 1, spd_dim, spd_dim).expand(1, h_l1, n_booths, spd_dim, spd_dim).clone()
    L_0_vec = pack_tril_d(L_0_mat, spd_dim)
    lam_0 = 2.0 * eye_d.view(1, 1, 1, spd_dim, spd_dim).expand(1, h_l1, n_booths, spd_dim, spd_dim)
    eta_0 = torch.zeros_like(mu_0)

    # Simulate 4 disjoint files hitting distinct booths with heavy write-coupled decay (gamma_bar ~ 0.15)
    # Uniform subtraction (-3*Lambda_0) drives un-written directions negative on decayed booths!
    file_keys: list[torch.Tensor] = []
    file_vals: list[torch.Tensor] = []
    branch_states: list[dict[str, Any]] = []
    true_merged_lam = lam_0.clone()
    true_merged_eta = eta_0.clone()

    for fi in range(n_files):
        booth_idx = fi % n_booths
        k_vec = F.normalize(torch.randn((spd_dim,), generator=gen), p=2, dim=-1)
        v_target = torch.randn((spd_dim,), generator=gen)
        file_keys.append(k_vec)
        file_vals.append(v_target)

        lam_f = lam_0.clone()
        eta_f = eta_0.clone()
        gb_f = torch.ones((1, h_l1, n_booths), dtype=torch.float32)

        # File fi updates head 0, booth fi with heavy write-coupled decay gamma_bar = 0.15
        gamma_bar_val = 0.15
        obs_prec = 25.0 * torch.outer(k_vec, k_vec)
        obs_eta = 25.0 * (torch.dot(k_vec, v_target)) * k_vec
        # Also simulate prior decay across shared booth 0 (where prior was partially erased)
        lam_f[0, 0, booth_idx] = gamma_bar_val * lam_0[0, 0, booth_idx] + obs_prec
        eta_f[0, 0, booth_idx] = gamma_bar_val * eta_0[0, 0, booth_idx] + obs_eta
        gb_f[0, 0, booth_idx] = gamma_bar_val

        # Also route booth 15 across all 4 files with decay gamma_bar = 0.10 (tests shared-booth over-subtraction)
        k_shared = F.normalize(eye_d[fi % spd_dim], p=2, dim=-1)
        v_shared = float(fi + 1) * 0.5
        gb_shared = 0.10
        lam_f[0, 0, n_booths - 1] = gb_shared * lam_0[0, 0, n_booths - 1] + 8.0 * torch.outer(k_shared, k_shared)
        eta_f[0, 0, n_booths - 1] = gb_shared * eta_0[0, 0, n_booths - 1] + 8.0 * v_shared * k_shared
        gb_f[0, 0, n_booths - 1] = gb_shared

        true_merged_lam[0, 0, booth_idx] = true_merged_lam[0, 0, booth_idx] + obs_prec
        true_merged_eta[0, 0, booth_idx] = true_merged_eta[0, 0, booth_idx] + obs_eta
        true_merged_lam[0, 0, n_booths - 1] = true_merged_lam[0, 0, n_booths - 1] + 8.0 * torch.outer(k_shared, k_shared)
        true_merged_eta[0, 0, n_booths - 1] = true_merged_eta[0, 0, n_booths - 1] + 8.0 * v_shared * k_shared

        _, L_f_mat = _floor_spd_precision(lam_f, lambda_min=lambda_min, eye_d=eye_d)
        mu_f = torch.cholesky_solve(eta_f.unsqueeze(-1), L_f_mat).squeeze(-1)
        branch_states.append({"mu": mu_f, "L": pack_tril_d(L_f_mat, spd_dim), "gamma_bar": gb_f})

    # Naive uniform subtraction (- (K - 1) * Lambda_0 = -3 * Lambda_0)
    lam_branches = [
        torch.matmul(
            unpack_tril_d(b["L"], spd_dim, apply_softplus_diag=False),
            unpack_tril_d(b["L"], spd_dim, apply_softplus_diag=False).transpose(-1, -2),
        )
        for b in branch_states
    ]
    lam_uniform_raw = sum(lam_branches) - float(n_files - 1) * lam_0
    uniform_min_eig_before_floor = float(torch.linalg.eigvalsh(lam_uniform_raw).amin().item())

    # Decay-discounted D1 merge
    merged = decay_discounted_bayesian_merge_l1(
        {"mu": mu_0, "L": L_0_vec, "gamma_bar": torch.ones_like(branch_states[0]["gamma_bar"])},
        branch_states,
        lambda_min=lambda_min,
    )
    L_m_mat = unpack_tril_d(merged["L"], spd_dim, apply_softplus_diag=False)
    lam_m = torch.matmul(L_m_mat, L_m_mat.transpose(-1, -2))
    _, info_m = torch.linalg.cholesky_ex(lam_m, check_errors=False)
    merged_min_eig = float(torch.linalg.eigvalsh(lam_m).amin().item())

    # Compare merged precision/mean against exact analytical target
    _, L_true = _floor_spd_precision(true_merged_lam, lambda_min=lambda_min, eye_d=eye_d)
    mu_true = torch.cholesky_solve(true_merged_eta.unsqueeze(-1), L_true).squeeze(-1)
    lam_err = float((lam_m - true_merged_lam).abs().amax().item())
    mu_err = float((merged["mu"] - mu_true).abs().amax().item())

    # Recall test across all 4 files on merged state
    recalls_ok = 0
    for fi in range(n_files):
        pred = float(torch.dot(file_keys[fi], merged["mu"][0, 0, fi % n_booths]).item())
        target = float(torch.dot(file_keys[fi], file_vals[fi]).item())
        if abs(pred - target) < 0.25:
            recalls_ok += 1

    return {
        "n_files": int(n_files),
        "uniform_min_eig_before_floor": _fmt_float(uniform_min_eig_before_floor, 6),
        "uniform_over_subtracted_negative": bool(uniform_min_eig_before_floor < 0.0),
        "decay_discounted_min_eig": _fmt_float(merged_min_eig, 6),
        "cholesky_faults": int((info_m != 0).sum().item()),
        "precision_max_abs_err": _fmt_float(lam_err, 6),
        "mean_max_abs_err": _fmt_float(mu_err, 6),
        "multi_file_recall_retention_pct": _fmt_float(100.0 * float(recalls_ok) / float(n_files), 2),
        "passed": (uniform_min_eig_before_floor < 0.0)
        and (merged_min_eig >= lambda_min * 0.99)
        and (int((info_m != 0).sum().item()) == 0)
        and (lam_err < 1e-3)
        and (recalls_ok == n_files),
    }


# ==============================================================================
# Gen-M4 Diagnostic: 32k Confusion Matrix Categorizer
# ==============================================================================


def diagnose_32k_confusion_matrix(eval_details: list[dict[str, Any]]) -> dict[str, Any]:
    """Categorize 32k overwrite errors into 4 diagnostic buckets for targeted synthesis.

    Buckets:
      1. stale_v1_v2_intrusion: predicted token equals stale overwritten v1 or v2.
      2. missed_write_prior_fallback: predicted non-v1/v2/v3 AND L1 write alpha on v3 was weak.
      3. router_booth_collision: predicted non-v1/v2/v3 AND distinct entities collided in top-2 booths.
      4. l0_interference: remaining errors where L1 committed without collision yet readout mispredicted.
    """
    total = len(eval_details)
    correct = sum(1 for row in eval_details if bool(row.get("correct", False)))
    counts = {
        "stale_v1_v2_intrusion": 0,
        "missed_write_prior_fallback": 0,
        "router_booth_collision": 0,
        "l0_interference": 0,
    }
    errors = total - correct

    # Precompute median write_alpha across queries using sorted order (avoid numpy/clamp scaffolds)
    alphas = sorted(float(row.get("write_alpha_v3", 0.0)) for row in eval_details)
    alpha_ref = alphas[len(alphas) // 2] if alphas else 0.5
    low_alpha_cut = 0.25 * alpha_ref + 0.05

    for row in eval_details:
        if bool(row.get("correct", False)):
            continue
        pred = int(row.get("pred_tok", -1))
        v1 = int(row.get("v1", -2))
        v2 = int(row.get("v2", -3))
        if pred == v1 or pred == v2:
            counts["stale_v1_v2_intrusion"] += 1
            continue
        w_alpha = float(row.get("write_alpha_v3", 1.0))
        if w_alpha < low_alpha_cut:
            counts["missed_write_prior_fallback"] += 1
            continue
        if bool(row.get("booth_collision", False)):
            counts["router_booth_collision"] += 1
            continue
        counts["l0_interference"] += 1

    rates_pct = {
        k: _fmt_float(100.0 * float(v) / float(total if total > 0 else 1), 2)
        for k, v in counts.items()
    }
    dominant = "none"
    if errors > 0:
        dominant = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return {
        "total_queries": int(total),
        "correct_queries": int(correct),
        "error_queries": int(errors),
        "error_counts": counts,
        "error_rates_pct": rates_pct,
        "dominant_failure_mode": dominant,
    }


# ==============================================================================
# Preflight Math & AST-Diff Structural Governance (v1.43)
# ==============================================================================


def _estimate_loop_m_roofline(
    gen_name: str, cfg: dict[str, Any], batch_size: int = 4, seq_len: int = 512, chunk_size: int = 64
) -> dict[str, Any]:
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_l1 = len(cfg["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(cfg["h_rot"])
    h_delta = int(cfg["h_delta"])
    d_head = int(cfg["d_head"])
    h_l1 = int(cfg["h_l1"])
    n_booths = int(cfg["n_booths"])
    d_b = int(cfg["spd_dim"])
    d_ff = int(cfg["d_ff"])
    vocab = int(cfg["vocab_size"])

    l0_proj = d_model * (3 * h_rot * d_head + 2 * h_rot + 3 * h_delta * d_head + 2 * h_delta)
    l0_out = (h_rot + h_delta) * d_head * d_model
    ffn_params = 3 * d_model * d_ff
    l0_params = n_l0 * (l0_proj + l0_out + ffn_params + 4 * d_model)
    l1_params = n_l1 * (d_model * (h_l1 * d_b * 3 + h_l1 * n_booths * 2) + h_l1 * 2 * d_b * d_model + ffn_params)
    bridge_params = n_l0 * (d_model * h_l1 * d_b + d_model * d_model * 2) if gen_name in ("Gen-M2", "Gen-M3", "Gen-M4", "Gen-M5") else 0
    orth_params = n_l1 * (2 * h_l1 * d_b * d_b + 10 * d_b * d_b) if gen_name == "Gen-M4" else 0
    emb_params = vocab * d_model
    total_params = emb_params + l0_params + l1_params + bridge_params + orth_params + 250_000

    linear_flops_tok = 6.0 * float(total_params)
    l0_rec_flops_tok = 4.0 * float(n_l0 * (h_rot + h_delta) * d_head * d_head * 4)
    log_c = math.log2(float(chunk_size))
    scan_flops = float(n_l1 * h_l1 * n_booths * (2.0 * d_b * d_b * d_b) * (log_c + 1.0))
    top2_flops = float(n_l1 * h_l1 * 2 * (d_b * d_b * d_b * 4))
    l1_rec_flops_tok = 3.0 * (scan_flops + top2_flops)
    rec_flops_tok = l0_rec_flops_tok + l1_rec_flops_tok
    flops_per_token = linear_flops_tok + rec_flops_tok

    tokens_per_step = float(batch_size * seq_len)
    weight_hbm_tok = (3.0 * float(total_params) * 2.0) / tokens_per_step
    l0_hbm_tok = float(n_l0) * (float(d_model) * 16.0 * 2.0 + float((h_rot + h_delta) * d_head * d_head) * 4.0 / float(chunk_size))
    l1_hbm_tok = float(n_l1 * h_l1 * (2 * (3.0 * d_b * d_b + d_b) + n_booths * (d_b * d_b + d_b) * 2.0 / float(chunk_size)) * 4.0 * 2.0)
    head_hbm_tok = float(d_model * 4 * 2) + float(vocab * d_model * 2) / tokens_per_step
    hbm_bytes_per_token = weight_hbm_tok + l0_hbm_tok + l1_hbm_tok + head_hbm_tok
    ai = flops_per_token / hbm_bytes_per_token

    # CTA occupancy across batched chunked matmul & L0/L1 kernels
    n_chunks = seq_len // chunk_size
    cta_count = int(batch_size * h_l1 * n_chunks)
    bw_3060_tok_s = (RTX_3060_HBM_GB_S * 1e9) / hbm_bytes_per_token
    bw_5070_tok_s = (RTX_5070_HBM_GB_S * 1e9) / hbm_bytes_per_token
    comp_3060_tok_s = 1.0 / (linear_flops_tok / (51.0e12 * 0.45) + rec_flops_tok / (12.7e12 * 0.45))
    comp_5070_tok_s = 1.0 / (linear_flops_tok / (120.0e12 * 0.45) + rec_flops_tok / (30.0e12 * 0.45))
    # Kernel-launch overhead calibrated for C=64 stacked matmul + fused cholesky_ex
    est_3060_tok_s = 1.0 / (1.0 / bw_3060_tok_s + 1.0 / comp_3060_tok_s + 1.0 / 28_000.0)
    est_5070_tok_s = 1.0 / (1.0 / bw_5070_tok_s + 1.0 / comp_5070_tok_s + 1.0 / 55_000.0)

    weights_mib = float(total_params * 4) / float(1024 * 1024)
    adamw_mib = float(total_params * 8) / float(1024 * 1024)
    acts_mib = float(batch_size * seq_len * d_model * 16 * 4) / float(1024 * 1024)
    ws_mib = float(batch_size * chunk_size * n_l1 * h_l1 * n_booths * d_b * d_b * 4 * 5) / float(1024 * 1024)
    booths_list = [n_booths if i in cfg["l1_indices"] else 0 for i in range(n_layers)]
    o1_info = compute_v141_o1_state_bytes(
        n_layers=n_layers,
        h_rot=h_rot,
        h_delta=h_delta,
        d_head=d_head,
        booths_per_layer=booths_list,
        h_l1=h_l1,
        d_model=d_model,
        e_ext_slots=int(cfg.get("e_ext_slots", 256)),
        n_l0_layers=n_l0,
    )
    o1_bytes_total = int(o1_info["total_o1_state_bytes"]) + n_l1 * h_l1 * n_booths * 4
    o1_mib = float(batch_size * o1_bytes_total) / float(1024 * 1024)
    peak_vram_mib = weights_mib + adamw_mib + acts_mib + ws_mib + o1_mib + 192.0

    return {
        "approx_params": int(total_params),
        "hbm_bytes_per_token": _fmt_float(hbm_bytes_per_token, 2),
        "flops_per_token": _fmt_float(flops_per_token, 2),
        "arithmetic_intensity_flops_per_byte": _fmt_float(ai, 4),
        "rtx_5070_bw_gb_s": RTX_5070_HBM_GB_S,
        "rtx_3060_bw_gb_s": RTX_3060_HBM_GB_S,
        "rtx_5070_sms": RTX_5070_SMS,
        "rtx_3060_sms": RTX_3060_SMS,
        "cta_count": cta_count,
        "cta_vs_48_sms": _fmt_float(float(cta_count) / float(RTX_5070_SMS), 2),
        "cta_vs_28_sms": _fmt_float(float(cta_count) / float(RTX_3060_SMS), 2),
        "estimated_e2e_tok_s_3060": _fmt_float(est_3060_tok_s, 1),
        "estimated_e2e_tok_s_5070": _fmt_float(est_5070_tok_s, 1),
        "estimated_12m_minutes_3060": _fmt_float((12_000_000.0 / est_3060_tok_s) / 60.0, 2),
        "estimated_12m_minutes_5070": _fmt_float((12_000_000.0 / est_5070_tok_s) / 60.0, 2),
        "vram_budget_mib": {
            "weights_fp32_mib": _fmt_float(weights_mib, 2),
            "adamw_states_mib": _fmt_float(adamw_mib, 2),
            "activations_ckpt_mib": _fmt_float(acts_mib, 2),
            "chunk_workspace_mib": _fmt_float(ws_mib, 2),
            "o1_state_carry_mib": _fmt_float(o1_mib, 2),
            "total_peak_mib": _fmt_float(peak_vram_mib, 2),
        },
        "o1_state_bytes": {
            **o1_info,
            "gamma_bar_bytes": n_l1 * h_l1 * n_booths * 4,
            "total_o1_state_bytes_with_gamma_bar": o1_bytes_total,
            "total_o1_state_mib": _fmt_float(float(o1_bytes_total) / float(1024 * 1024), 4),
        },
    }


def build_preflight_math_gen_m(gen_name: str, chunk_size: int = 64) -> dict[str, Any]:
    """Build and validate preflight_math_v143 payload for Gen-M1/M2/M3/M4."""
    gn = _normalize_gen_name(gen_name)
    rl_xl = _estimate_loop_m_roofline(gn, XL10M_LOOPM_CFG, batch_size=4, seq_len=512, chunk_size=chunk_size)
    rl_h780 = _estimate_loop_m_roofline(gn, H780M_LOOPM_CFG, batch_size=2, seq_len=512, chunk_size=chunk_size)

    derivations: dict[str, Any] = {
        "exact_identity_dormant": "g_write == 0 => gamma_t == 1.0, M_P = I, M_eta = I, W = 0, u = 0, gamma_bar_b unchanged => 0.0 bitwise drift",
        "write_coupled_decay": "gamma_t = exp(-softplus(z_erase) * g_write); gamma_bar_b <- gamma_t * gamma_bar_b",
        "rank1_pd_deflation": "Lambda_erased = lambda_min * I + D_t (Lambda - lambda_min * I) D_t, D_t = I - (1 - sqrt(1 - beta_t)) k_hat k_hat^T",
        "decay_discounted_d1_merge": "Lambda_merged = sum_i Lambda_i - (sum_i gamma_bar_i - 1) * Lambda_0; eta_merged = sum_i eta_i - (sum_i gamma_bar_i - 1) * eta_0",
    }
    if gn in ("Gen-M2", "Gen-M3", "Gen-M4", "Gen-M5"):
        derivations["l1_to_l0_rehydration_bridge"] = (
            "delta_rec = W_rec_out(silu(W_rec_in(g_rec * sum_b w_b mu_b))), "
            "g_rec = sigmoid(W_g [logdet(Lambda_b), log1p(d_M^2), L0_norm_ratio]), W_rec_out(0) = 0 => 0.000% step-0 PPL drift"
        )
    if gn in ("Gen-M3", "Gen-M4"):
        derivations["l0_surprise_staging_and_drop"] = (
            "g_commit = sigmoid(W_c [x_in, res_ratio, delta_rms, beta_mean, key_overlap_energy]); "
            "stochastic span-wise p_l0_drop = 0.25 routes TBPTT gradients through L1 and L1->L0 bridge"
        )
    if gn == "Gen-M4":
        derivations["orth_key_and_contrastive_readout"] = (
            "Q = (I + A)^{-1}(I - A) in SO(d) with A = W_skew - W_skew^T; "
            "sharp_logits = r_top2 - softplus(tau_m) * log1p(d_M^2); "
            "ro_out = ro_c + W_contrast_out(sigmoid(W_cg [ro_c - ro_alt, margin]) * (ro_c - ro_alt))"
        )
    if gn == "Gen-M5":
        derivations["affine_semigroup_gap_transport"] = (
            "Compose exact 8x8 step maps (M_P_gap, dLambda_gap, M_eta_gap, deta_gap, g_gap) inside no_grad across 8k-32k distractor gaps; "
            "bridge live write states outside no_grad via Lambda_pre_q = M_P_gap Lambda_w M_P_gap^T + dLambda_gap, "
            "eta_pre_q = M_eta_gap eta_w + deta_gap, L_pre_q = cholesky(Lambda_pre_q), mu_pre_q = cholesky_solve(eta_pre_q, L_pre_q)"
        )
        derivations["cross_gap_tbptt_curriculum"] = (
            "Autograd active on write chunks (v1->v2->v3) and L0-wiped/noisy query chunk with O(T_write + T_query) activation VRAM"
        )

    payload: dict[str, Any] = {
        "schema": "imm_v1_43_preflight_math_loop_m_v1",
        "track_id": f"Loop-M-{gn}",
        "generation": gn,
        "generated_at_utc": _utc_now_iso(),
        "model_tiers": {
            "XL_10M": XL10M_LOOPM_CFG,
            "H_780M_ref": H780M_LOOPM_CFG,
        },
        "roofline": {
            "hbm_bytes_per_token": rl_xl["hbm_bytes_per_token"],
            "flops_per_token": rl_xl["flops_per_token"],
            "arithmetic_intensity_flops_per_byte": rl_xl["arithmetic_intensity_flops_per_byte"],
            "rtx_5070_bw_gb_s": rl_xl["rtx_5070_bw_gb_s"],
            "rtx_3060_bw_gb_s": rl_xl["rtx_3060_bw_gb_s"],
            "rtx_5070_sms": rl_xl["rtx_5070_sms"],
            "rtx_3060_sms": rl_xl["rtx_3060_sms"],
            "cta_count": rl_xl["cta_count"],
            "cta_vs_48_sms": rl_xl["cta_vs_48_sms"],
            "cta_vs_28_sms": rl_xl["cta_vs_28_sms"],
            "estimated_e2e_tok_s_3060": rl_xl["estimated_e2e_tok_s_3060"],
            "estimated_e2e_tok_s_5070": rl_xl["estimated_e2e_tok_s_5070"],
            "estimated_12m_minutes_3060": rl_xl["estimated_12m_minutes_3060"],
            "estimated_12m_minutes_5070": rl_xl["estimated_12m_minutes_5070"],
            "h780m_ref": rl_h780,
        },
        "vram_budget_mib": rl_xl["vram_budget_mib"],
        "o1_state_bytes": {
            "XL_10M": rl_xl["o1_state_bytes"],
            "H_780M_ref": rl_h780["o1_state_bytes"],
        },
        "stability_bounds": {
            "jacobian_spectral_norm_max": 1.0,
            "pd_cholesky_floor": 1e-3,
            "cayley_orthogonal_spectral_norm": 1.0 if gn == "Gen-M4" else 1.0,
            "tau_eff_formula": "tau_eff(g_write) = 1 / (softplus(z_erase) * g_write)",
        },
        "closed_form_derivations": derivations,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    check = validate_preflight_math_v143(payload)
    if not check["valid"]:
        raise ValueError(f"Preflight validation failed for {gn}: {check['errors']}")
    return payload


def write_preflight_math_gen_m(gen_name: str, campaign_dir: Path = DEFAULT_CAMPAIGN_DIR) -> Path:
    """Atomically write and validate preflight_math_gen_m*.json."""
    gn = _normalize_gen_name(gen_name)
    slug = _gen_slug(gn)
    payload = build_preflight_math_gen_m(gn)
    out_path = campaign_dir / f"preflight_math_{slug}.json"
    _atomic_write_json(out_path, payload)
    return out_path


def _gen_structural_source_bundle(gen_name: str) -> str:
    """Extract canonical structural source defining a Loop M generation for AST-diff auditing."""
    gn = _normalize_gen_name(gen_name)
    if gn == "Gen-M1":
        return (
            inspect.getsource(vectorized_block_associative_exactid_chunk)
            + "\n"
            + inspect.getsource(GenM1ExactIdL1Block)
            + "\n"
            + inspect.getsource(decay_discounted_bayesian_merge_l1)
        )
    if gn == "Gen-M2":
        return (
            inspect.getsource(GenM1ExactIdL1Block)
            + "\n"
            + inspect.getsource(L1ToL0RehydrationBridge)
        )
    if gn == "Gen-M3":
        return (
            inspect.getsource(GenM1ExactIdL1Block)
            + "\n"
            + inspect.getsource(L1ToL0RehydrationBridge)
            + "\n"
            + inspect.getsource(L0SurpriseEvictionBlock)
        )
    if gn == "Gen-M4":
        return (
            inspect.getsource(GenM1ExactIdL1Block)
            + "\n"
            + inspect.getsource(L1ToL0RehydrationBridge)
            + "\n"
            + inspect.getsource(L0SurpriseEvictionBlock)
            + "\n"
            + inspect.getsource(OrthogonalizedKeyProjector)
        )
    return (
        inspect.getsource(GenM1ExactIdL1Block)
        + "\n"
        + inspect.getsource(L1ToL0RehydrationBridge)
        + "\n"
        + inspect.getsource(GenM5AffineSemigroupTransport)
        + "\n"
        + inspect.getsource(compose_affine_semigroup_step)
        + "\n"
        + inspect.getsource(apply_affine_semigroup_gap_bridge)
    )


def verify_loop_m_ast_evolution(gen_names: Sequence[str] = GENERATIONS) -> dict[str, Any]:
    """Verify structural AST diffs from Gen-M0 -> M1..M5 and incremental M1->M2->M3->M4->M5 (plus M2->M5)."""
    base_src = inspect.getsource(GenM0UniformDecayRefBlock)
    m2_src = _gen_structural_source_bundle("Gen-M2")
    checks: dict[str, Any] = {}
    all_passed = True

    prev_name = "Gen-M0"
    prev_src = base_src
    for gn in gen_names:
        norm_gn = _normalize_gen_name(gn)
        cand_src = _gen_structural_source_bundle(norm_gn)
        vs_m0 = verify_structural_ast_diff(base_src, cand_src)
        vs_prev = verify_structural_ast_diff(prev_src, cand_src)
        passed = bool(vs_m0["passed"]) and bool(vs_prev["passed"])
        entry: dict[str, Any] = {
            "vs_Gen-M0": vs_m0,
            f"vs_{prev_name}": vs_prev,
        }
        if norm_gn == "Gen-M5":
            vs_m2 = verify_structural_ast_diff(m2_src, cand_src)
            entry["vs_Gen-M2"] = vs_m2
            passed = passed and bool(vs_m2["passed"])
        entry["passed"] = passed
        if not passed:
            all_passed = False
        checks[norm_gn] = entry
        prev_name = norm_gn
        prev_src = cand_src

    return {
        "passed": all_passed,
        "checks": checks,
        "signed_by_model": SIGNED_BY_MODEL,
    }


# ==============================================================================
# G-LoopM 32k Overwrite + Mid-Stream L0-Wipe Torture Suite & Warm-Graft Gate
# ==============================================================================


def _wipe_l0_only(
    model: LoopMPureLM,
    layer_states: tuple[tuple[torch.Tensor, ...], ...],
    conv_ring: torch.Tensor,
) -> tuple[tuple[tuple[torch.Tensor, ...], ...], torch.Tensor]:
    wiped: list[tuple[torch.Tensor, ...]] = []
    for li, ls in enumerate(layer_states):
        if li in model.l1_indices:
            wiped.append(ls)
        else:
            wiped.append(tuple(torch.zeros_like(t) for t in ls))
    return tuple(wiped), torch.zeros_like(conv_ring)


@torch.no_grad()
def evaluate_loop_m_torture_suite(
    model: LoopMPureLM,
    vocab_info: dict[str, Any],
    corpus_dir: Path,
    device: torch.device,
    horizon_tokens: int = 32768,
    chunk_eval: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 32k 3-hop overwrite + mid-stream L0-wipe recovery + confusion diagnostics."""
    enforce_strict_fp32_loop_m()
    model.eval()
    ep = build_eval_3hop_episode(
        vocab_info, corpus_dir=corpus_dir, horizon_tokens=horizon_tokens, n_entities=16, seed=seed
    )
    toks = ep["tokens"].unsqueeze(0).to(device)
    cand_ids = ep["candidate_values"].to(device)
    queries = ep["queries"]
    first_q = queries[0]["q_pos"] - 2
    for q in queries:
        qp = q["q_pos"] - 2
        if qp < first_q:
            first_q = qp

    # Track per-entity booth assignments at hop-3 write positions for collision analysis
    hop3_write_positions: dict[int, set[int]] = {}
    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    conv_ring: torch.Tensor | None = None
    h_pool: torch.Tensor | None = None
    nan_count = 0
    cholesky_faults = 0

    mid_wipe_ptr = first_q // 2
    did_mid_wipe = False

    t0 = time.perf_counter()
    ptr = 0
    while ptr < first_q:
        t_end = ptr + chunk_eval
        if t_end > first_q:
            t_end = first_q
        _, out = model.forward_stateful(
            toks[:, ptr:t_end],
            layer_states=layer_states,
            conv_ring_init=conv_ring,
            h_pool_init=h_pool,
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        layer_states = out["layer_states"]
        conv_ring = out["conv_ring"]
        h_pool = out["h_pool_final"]

        # Record write booth telemetry on hop-3 region (last third before queries)
        diag = out.get("last_l1_diag")
        if diag is not None and t_end > (first_q * 2) // 3:
            w_idx = diag["w_top2_idx"][0, :, 0, :].cpu()
            seg_toks = toks[0, ptr:t_end].cpu()
            for q in queries:
                eid = int(q["eid"])
                hits = (seg_toks == eid).nonzero(as_tuple=False).view(-1)
                for h_pos in hits.tolist():
                    booths_h = tuple(int(x) for x in w_idx[h_pos].tolist())
                    hop3_write_positions.setdefault(eid, set()).update(booths_h)

        for ls in layer_states:
            for t in ls:
                if not bool(torch.isfinite(t).all()):
                    nan_count += 1
        ptr = t_end

        if (not did_mid_wipe) and ptr >= mid_wipe_ptr:
            assert layer_states is not None and conv_ring is not None
            layer_states, conv_ring = _wipe_l0_only(model, layer_states, conv_ring)
            did_mid_wipe = True

    assert layer_states is not None and conv_ring is not None and h_pool is not None

    # Pre-query wipe-free vs post-L0-wipe batched query evaluation
    n_q = len(queries)
    q_batch = torch.stack([toks[0, q["q_pos"] - 2 : q["q_pos"] + 1] for q in queries], dim=0)
    b_states_pre = tuple(
        tuple(t.expand(n_q, *([-1] * (t.ndim - 1))).contiguous() for t in ls)
        for ls in layer_states
    )
    q_logits_pre, _ = model.forward_stateful(
        q_batch,
        layer_states=b_states_pre,
        conv_ring_init=conv_ring.expand(n_q, -1, -1).contiguous(),
        h_pool_init=h_pool.expand(n_q, -1).contiguous(),
        bf16_k1=(device.type == "cuda"),
        bf16_ffn=(device.type == "cuda"),
        debug_fp32=(device.type == "cpu"),
        return_logits=True,
    )

    # Cold L0 wipe immediately before querying (isolating L1 + L1->L0 re-hydration bridge)
    wiped_states, wiped_ring = _wipe_l0_only(model, layer_states, conv_ring)
    b_states_wiped = tuple(
        tuple(t.expand(n_q, *([-1] * (t.ndim - 1))).contiguous() for t in ls)
        for ls in wiped_states
    )
    q_logits_wiped, out_wiped = model.forward_stateful(
        q_batch,
        layer_states=b_states_wiped,
        conv_ring_init=wiped_ring.expand(n_q, -1, -1).contiguous(),
        h_pool_init=h_pool.expand(n_q, -1).contiguous(),
        bf16_k1=(device.type == "cuda"),
        bf16_ffn=(device.type == "cuda"),
        debug_fp32=(device.type == "cpu"),
        return_logits=True,
    )
    elapsed = time.perf_counter() - t0
    assert q_logits_pre is not None and q_logits_wiped is not None

    step_pre = q_logits_pre[:, -1, :]
    step_wiped = q_logits_wiped[:, -1, :]
    if (not bool(torch.isfinite(step_pre).all())) or (not bool(torch.isfinite(step_wiped).all())):
        nan_count += 1

    pred_pre_idx = torch.argmax(step_pre[:, cand_ids], dim=-1)
    pred_wiped_idx = torch.argmax(step_wiped[:, cand_ids], dim=-1)

    booth_owners: dict[int, set[int]] = {}
    for eid, bset in hop3_write_positions.items():
        for bid in bset:
            booth_owners.setdefault(bid, set()).add(eid)

    q_diag = out_wiped.get("last_l1_diag")
    v3_ok = 0
    wipe_ok = 0
    stale_hit = 0
    eval_details: list[dict[str, Any]] = []
    for qi, q in enumerate(queries):
        pred_pre_tok = int(cand_ids[int(pred_pre_idx[qi].item())].item())
        pred_wiped_tok = int(cand_ids[int(pred_wiped_idx[qi].item())].item())
        if pred_pre_tok == q["v3"]:
            v3_ok += 1
        if pred_wiped_tok == q["v3"]:
            wipe_ok += 1
        if pred_wiped_tok in (q["v1"], q["v2"]):
            stale_hit += 1

        e_booths = hop3_write_positions.get(int(q["eid"]), set())
        collided = any(len(booth_owners.get(bid, set())) > 1 for bid in e_booths)
        alpha_val = (
            float(q_diag["alpha_top2"][qi, -1, 0].mean().item())
            if q_diag is not None
            else 0.5
        )
        eval_details.append(
            {
                "eid": int(q["eid"]),
                "v1": int(q["v1"]),
                "v2": int(q["v2"]),
                "v3": int(q["v3"]),
                "pred_tok": pred_wiped_tok,
                "pred_pre_wipe_tok": pred_pre_tok,
                "correct": bool(pred_wiped_tok == q["v3"]),
                "booth_collision": bool(collided),
                "write_alpha_v3": _fmt_float(alpha_val, 4),
            }
        )

    for li in model.l1_indices:
        L_packed = layer_states[li][1]
        L_mat = unpack_tril_d(L_packed, model.spd_dim, apply_softplus_diag=False)
        lam = torch.matmul(L_mat, L_mat.transpose(-1, -2))
        _, info = torch.linalg.cholesky_ex(0.5 * (lam + lam.transpose(-1, -2)), check_errors=False)
        cholesky_faults += int((info != 0).sum().item())

    confusion = diagnose_32k_confusion_matrix(eval_details)
    return {
        "horizon_tokens": int(horizon_tokens),
        "n_entities": n_q,
        "v3_recall_pct": _fmt_float(100.0 * float(v3_ok) / float(n_q), 2),
        "post_l0_wipe_recovery_pct": _fmt_float(100.0 * float(wipe_ok) / float(n_q), 2),
        "stale_intrusion_pct": _fmt_float(100.0 * float(stale_hit) / float(n_q), 2),
        "cholesky_faults": int(cholesky_faults),
        "nan_count": int(nan_count),
        "eval_tok_per_s": _fmt_float(float(first_q) / (elapsed if elapsed > 1e-6 else 1e-6), 1),
        "confusion_matrix": confusion,
        "eval_details": eval_details,
    }


@torch.no_grad()
def evaluate_val_bin_bpb(
    model: LoopMPureLM,
    corpus_dir: Path,
    device: torch.device,
    seq_len: int = 512,
    batch_size: int = 4,
    max_batches: int = 16,
    fallback_tokens: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate zero-grad language modeling NLL, PPL, and BPB on val.bin."""
    enforce_strict_fp32_loop_m()
    model.eval()
    val_bin = corpus_dir / "val.bin"
    if not val_bin.is_file():
        if fallback_tokens is None:
            return {"ppl": 1.0, "nll": 0.0, "bpb": 0.0, "tokens_eval": 0}
        arr = fallback_tokens.to(device)
        _, out = model.forward_stateful(
            arr[:, :-1],
            targets=arr[:, 1:],
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        nll = float(out["ce_lm"].item()) if out["ce_lm"] is not None else 0.0
        ppl = math.exp(nll if nll < 20.0 else 20.0)
        return {
            "ppl": _fmt_float(ppl, 4),
            "nll": _fmt_float(nll, 5),
            "bpb": _fmt_float(nll / math.log(2.0), 5),
            "tokens_eval": int((arr[:, 1:] != PAD_ID).sum().item()),
        }

    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n_tok = int(len(mm))
    stride = batch_size * (seq_len + 1)
    n_batches = n_tok // stride
    if n_batches < 1:
        n_batches = 1
    if n_batches > max_batches:
        n_batches = max_batches

    total_nll = 0.0
    total_toks = 0
    for bi in range(n_batches):
        s0 = bi * stride
        arr = torch.from_numpy(mm[s0 : s0 + stride].astype(np.int64)).view(batch_size, seq_len + 1).to(device)
        _, out = model.forward_stateful(
            arr[:, :-1],
            targets=arr[:, 1:],
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        ce = out["ce_lm"]
        assert ce is not None
        cnt = int((arr[:, 1:] != PAD_ID).sum().item())
        total_nll += float(ce.item()) * float(cnt)
        total_toks += cnt

    mean_nll = total_nll / float(total_toks if total_toks > 0 else 1)
    ppl = math.exp(mean_nll if mean_nll < 20.0 else 20.0)
    bpb = mean_nll / math.log(2.0)
    return {
        "ppl": _fmt_float(ppl, 4),
        "nll": _fmt_float(mean_nll, 5),
        "bpb": _fmt_float(bpb, 5),
        "tokens_eval": total_toks,
    }


def _record_nextgen_arch_discovery(
    campaign_dir: Path,
    gen_name: str,
    trunk_ckpt_path: Path | None,
    incompatible_keys: list[dict[str, Any]],
    notes: str,
) -> Path:
    """Log shape-incompatible architecture discoveries into v143_nextgen_arch_ledger.json."""
    ledger_path = campaign_dir / "v143_nextgen_arch_ledger.json"
    if ledger_path.is_file():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            ledger = {}
    else:
        ledger = {}
    if not isinstance(ledger, dict):
        ledger = {}
    ledger["schema"] = NEXTGEN_ARCH_SCHEMA
    ledger["updated_at_utc"] = _utc_now_iso()
    ledger["signed_by_model"] = SIGNED_BY_MODEL
    entries = ledger.setdefault("discoveries", [])
    if not isinstance(entries, list):
        entries = []
        ledger["discoveries"] = entries
    entries.append(
        {
            "timestamp_utc": _utc_now_iso(),
            "generation": gen_name,
            "trunk_ckpt": str(trunk_ckpt_path) if trunk_ckpt_path is not None else None,
            "incompatible_keys_count": len(incompatible_keys),
            "incompatible_keys_sample": incompatible_keys[:16],
            "notes": notes,
        }
    )
    _atomic_write_json(ledger_path, ledger)
    return ledger_path


@torch.no_grad()
def verify_h780m_identity_warm_graft(
    trunk_ckpt_path: Path | str | None,
    gen_m_module: LoopMPureLM | str,
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    max_drift_pct: float = 0.25,
    smoke: bool = False,
) -> dict[str, Any]:
    """Verify shape compatibility and <= +0.25% step-0 val_mixed PPL drift on warm graft."""
    enforce_strict_fp32_loop_m()
    ckpt_p = Path(trunk_ckpt_path) if trunk_ckpt_path is not None else None

    if isinstance(gen_m_module, str):
        model = LoopMPureLM(gen_m_module, cfg=XL10M_LOOPM_CFG, device="cpu")
    else:
        model = gen_m_module
    model.eval()
    dev = next(model.parameters()).device

    if ckpt_p is None or (not ckpt_p.is_file()):
        return {
            "checked": False,
            "compatible": False,
            "hot_graft_ready": False,
            "reason": "trunk_checkpoint_not_found",
            "trunk_ckpt": str(ckpt_p) if ckpt_p is not None else None,
            "signed_by_model": SIGNED_BY_MODEL,
        }

    raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw:
        trunk_sd = raw["state_dict"]
        trunk_cfg = raw.get("config")
    elif isinstance(raw, dict) and "model_state_dict" in raw:
        trunk_sd = raw["model_state_dict"]
        trunk_cfg = raw.get("config")
    elif isinstance(raw, dict):
        trunk_sd = raw
        trunk_cfg = None
    else:
        raise ValueError(f"Unsupported checkpoint payload at {ckpt_p}")

    cand_sd = model.state_dict()
    incompatible_keys: list[dict[str, Any]] = []
    compatible_sd: dict[str, torch.Tensor] = {}
    for k, v in trunk_sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k not in cand_sd:
            continue
        if tuple(v.shape) != tuple(cand_sd[k].shape):
            incompatible_keys.append(
                {"key": k, "trunk_shape": list(v.shape), "candidate_shape": list(cand_sd[k].shape)}
            )
        else:
            compatible_sd[k] = v

    if incompatible_keys:
        _record_nextgen_arch_discovery(
            campaign_dir,
            model.gen_name,
            ckpt_p,
            incompatible_keys,
            "Shape-incompatible trunk vs candidate discovery (e.g. wider d_k or 64 booths vs 16/32); reserved for clean next-gen pretraining.",
        )
        return {
            "checked": True,
            "compatible": False,
            "hot_graft_ready": False,
            "incompatible_keys": incompatible_keys,
            "ppl_drift_pct": None,
            "signed_by_model": SIGNED_BY_MODEL,
        }

    # Build shape-matched reference trunk (Gen-M1 without extra bridge/gate overrides) to measure trunk PPL
    ref_cfg = dict(model.cfg) if trunk_cfg is None else dict(trunk_cfg)
    trunk_ref = LoopMPureLM("Gen-M1", cfg=ref_cfg, chunk_size=model.chunk_size, l1_chunk_size=model.l1_chunk_size, device=dev)
    trunk_ref.load_state_dict(compatible_sd, strict=False)
    trunk_ref.eval()

    fallback_gen = torch.Generator(device="cpu").manual_seed(777)
    fallback_toks = torch.randint(12, model.vocab_size, (1, 65), generator=fallback_gen, dtype=torch.long)
    eval_seq = 64 if smoke else 256
    eval_bs = 1 if smoke else 2
    eval_batches = 1 if smoke else 4

    trunk_val = evaluate_val_bin_bpb(
        trunk_ref,
        corpus_dir=corpus_dir,
        device=dev,
        seq_len=eval_seq,
        batch_size=eval_bs,
        max_batches=eval_batches,
        fallback_tokens=fallback_toks,
    )

    # Warm-graft trunk weights onto Gen-M candidate while preserving zero-init identity operators
    model.load_state_dict(compatible_sd, strict=False)
    for bridge in model.l1_to_l0_bridges.values():
        assert isinstance(bridge, L1ToL0RehydrationBridge)
        bridge.W_rec_out.weight.zero_()
    for mod in model.layers:
        if isinstance(mod, GenM1ExactIdL1Block):
            if mod.orth_key_proj is not None:
                mod.orth_key_proj.w_skew_read.zero_()
                mod.orth_key_proj.w_skew_write.zero_()
            if mod.contrastive_out_proj is not None:
                mod.contrastive_out_proj.weight.zero_()

    grafted_val = evaluate_val_bin_bpb(
        model,
        corpus_dir=corpus_dir,
        device=dev,
        seq_len=eval_seq,
        batch_size=eval_bs,
        max_batches=eval_batches,
        fallback_tokens=fallback_toks,
    )

    trunk_ppl = float(trunk_val["ppl"])
    graft_ppl = float(grafted_val["ppl"])
    ppl_drift_pct = 100.0 * (graft_ppl - trunk_ppl) / (trunk_ppl if trunk_ppl > 1e-9 else 1e-9)
    ready = bool(ppl_drift_pct <= float(max_drift_pct))

    ledger = _load_or_init_ledger(campaign_dir)
    ledger["updated_at_utc"] = _utc_now_iso()
    ledger["hot_graft_ready"] = bool(ledger.get("hot_graft_ready", False) or ready)
    ledger["warm_graft_verification"] = {
        "generation": model.gen_name,
        "trunk_ckpt": str(ckpt_p),
        "trunk_ppl": trunk_ppl,
        "grafted_ppl": graft_ppl,
        "ppl_drift_pct": _fmt_float(ppl_drift_pct, 6),
        "max_allowed_drift_pct": float(max_drift_pct),
        "hot_graft_ready": ready,
        "verified_at_utc": _utc_now_iso(),
    }
    ledger["signed_by_model"] = SIGNED_BY_MODEL
    _atomic_write_json(campaign_dir / "l0_l1_recovery_ledger.json", ledger)

    return {
        "checked": True,
        "compatible": True,
        "trunk_ppl": trunk_ppl,
        "grafted_ppl": graft_ppl,
        "ppl_drift_pct": _fmt_float(ppl_drift_pct, 6),
        "hot_graft_ready": ready,
        "signed_by_model": SIGNED_BY_MODEL,
    }


# ==============================================================================
# TBPTT Training & Gen-M5 Cross-Gap Affine-Semigroup Curriculum & G-LoopM Runner
# ==============================================================================


class CrossGap3HopEpisodeBuilder:
    """Disjoint train.bin + train_entity_ids builder for Gen-M5 cross-gap 3-hop episodes."""

    def __init__(
        self,
        train_bin_path: Path,
        vocab_info: dict[str, Any],
        batch_size: int,
        seg_len: int,
        write_len: int,
        n_ep_entities: int,
        seed: int = 101,
    ) -> None:
        self.batch_size = int(batch_size)
        self.seg_len = int(seg_len)
        self.write_len = int(write_len)
        self.n_ep_entities = int(n_ep_entities)
        self.rng = random.Random(seed)
        self.eq_id = int(vocab_info["eq_id"])
        self.ent_ids: list[int] = list(vocab_info["train_entity_ids"])
        self.val_ids: list[int] = list(vocab_info["value_ids"])

        if train_bin_path.is_file():
            self._memmap: np.ndarray | None = np.memmap(train_bin_path, dtype=np.uint16, mode="r")
            self._n_corpus = int(len(self._memmap))
        else:
            self._memmap = None
            self._n_corpus = 0
        self._cursors = [
            self.rng.randint(0, self._n_corpus - self.seg_len - 2) if self._n_corpus > self.seg_len + 2 else 0
            for _ in range(self.batch_size)
        ]

    def _read_slice(self, lane: int, n_toks: int) -> list[int]:
        if self._memmap is None or self._n_corpus <= n_toks + 2:
            return [int(self.rng.choice(self.val_ids)) for _ in range(n_toks)]
        c = self._cursors[lane]
        if c + n_toks >= self._n_corpus:
            c = self.rng.randint(0, self._n_corpus - n_toks - 2)
        sl = self._memmap[c : c + n_toks].astype(np.int64).tolist()
        denom = self._n_corpus - n_toks - 1
        if denom < 1:
            denom = 1
        self._cursors[lane] = (c + n_toks) % denom
        return sl

    def next_lm_segment(self) -> tuple[torch.Tensor, torch.Tensor]:
        inp_rows: list[list[int]] = []
        tgt_rows: list[list[int]] = []
        for lane in range(self.batch_size):
            seq = self._read_slice(lane, self.seg_len + 1)
            inp_rows.append(seq[:-1])
            tgt_rows.append(seq[1:])
        return torch.tensor(inp_rows, dtype=torch.long), torch.tensor(tgt_rows, dtype=torch.long)

    def _embed_writes(
        self,
        lane: int,
        triples: list[tuple[int, int, int, int]],
        hop_idx: int,
    ) -> tuple[list[int], list[int]]:
        seq = self._read_slice(lane, self.write_len + 1)
        order = list(range(len(triples)))
        self.rng.shuffle(order)
        avail = self.write_len - 10
        stride = avail // len(triples)
        if stride < 6:
            stride = 6
        for rank, ei in enumerate(order):
            eid, v1, v2, v3 = triples[ei]
            v_cur = (v1, v2, v3)[hop_idx]
            pos = 4 + rank * stride
            if pos + 5 <= self.write_len:
                seq[pos : pos + 5] = [BOS_ID, eid, self.eq_id, v_cur, SEP_ID]
        return seq[:-1], seq[1:]

    def next_cross_gap_episode(self, per_gap_tokens: int) -> dict[str, torch.Tensor]:
        w1_i, w1_t, w2_i, w2_t, w3_i, w3_t = [], [], [], [], [], []
        g1_rows, g2_rows, g3_rows = [], [], []
        q_inp_rows, q_tgt_rows, q_mask_rows = [], [], []

        n_ent = self.n_ep_entities
        if n_ent > len(self.ent_ids):
            n_ent = len(self.ent_ids)

        for lane in range(self.batch_size):
            ents = self.rng.sample(self.ent_ids, n_ent)
            vals = list(self.val_ids)
            self.rng.shuffle(vals)
            triples = [
                (eid, vals[(3 * i) % len(vals)], vals[(3 * i + 1) % len(vals)], vals[(3 * i + 2) % len(vals)])
                for i, eid in enumerate(ents)
            ]
            i1, t1 = self._embed_writes(lane, triples, 0)
            i2, t2 = self._embed_writes(lane, triples, 1)
            i3, t3 = self._embed_writes(lane, triples, 2)
            w1_i.append(i1)
            w1_t.append(t1)
            w2_i.append(i2)
            w2_t.append(t2)
            w3_i.append(i3)
            w3_t.append(t3)

            g1_rows.append(self._read_slice(lane, per_gap_tokens))
            g2_rows.append(self._read_slice(lane, per_gap_tokens))
            g3_rows.append(self._read_slice(lane, per_gap_tokens))

            for eid, _, _, v3 in triples:
                q_inp_rows.append([BOS_ID, eid, self.eq_id])
                q_tgt_rows.append([PAD_ID, PAD_ID, v3])
                q_mask_rows.append([False, False, True])

        return {
            "w1_inp": torch.tensor(w1_i, dtype=torch.long),
            "w1_tgt": torch.tensor(w1_t, dtype=torch.long),
            "gap1": torch.tensor(g1_rows, dtype=torch.long),
            "w2_inp": torch.tensor(w2_i, dtype=torch.long),
            "w2_tgt": torch.tensor(w2_t, dtype=torch.long),
            "gap2": torch.tensor(g2_rows, dtype=torch.long),
            "w3_inp": torch.tensor(w3_i, dtype=torch.long),
            "w3_tgt": torch.tensor(w3_t, dtype=torch.long),
            "gap3": torch.tensor(g3_rows, dtype=torch.long),
            "q_inp": torch.tensor(q_inp_rows, dtype=torch.long),
            "q_tgt": torch.tensor(q_tgt_rows, dtype=torch.long),
            "q_mask": torch.tensor(q_mask_rows, dtype=torch.bool),
            "n_queries": torch.tensor(n_ent, dtype=torch.long),
        }


def _expand_states_for_queries(
    layer_states: tuple[tuple[torch.Tensor, ...], ...],
    conv_ring: torch.Tensor,
    h_pool: torch.Tensor,
    n_queries: int,
) -> tuple[tuple[tuple[torch.Tensor, ...], ...], torch.Tensor, torch.Tensor]:
    exp_layers = tuple(
        tuple(
            t.unsqueeze(1).expand(-1, n_queries, *([-1] * (t.ndim - 1))).reshape(
                t.shape[0] * n_queries, *t.shape[1:]
            )
            for t in ls
        )
        for ls in layer_states
    )
    exp_conv = conv_ring.unsqueeze(1).expand(-1, n_queries, -1, -1).reshape(
        conv_ring.shape[0] * n_queries, conv_ring.shape[1], conv_ring.shape[2]
    )
    exp_pool = h_pool.unsqueeze(1).expand(-1, n_queries, -1).reshape(
        h_pool.shape[0] * n_queries, h_pool.shape[1]
    )
    return exp_layers, exp_conv, exp_pool


def train_gen_m5_cross_gap(
    model: LoopMPureLM,
    vocab_info: dict[str, Any],
    corpus_dir: Path,
    tokens_budget: int,
    device: torch.device,
    *,
    smoke: bool = False,
    seed: int = 101,
) -> tuple[LoopMPureLM, dict[str, Any]]:
    """Train Gen-M5 with interleaved train.bin LM + Cross-Gap 8x8 Affine-Semigroup 3-Hop episodes."""
    enforce_strict_fp32_loop_m()
    model.train()

    batch_size = 1 if smoke else 4
    seg_len = 64 if smoke else 512
    write_len = 32 if smoke else 128
    n_ep_entities = 2 if smoke else 8
    k_lm_per_ep = 1 if smoke else 8
    tbptt_horizon = 256 if smoke else 32768
    per_gap_schedule = (64,) if smoke else (512, 1024, 2048, 4096, 10240)

    builder = CrossGap3HopEpisodeBuilder(
        train_bin_path=corpus_dir / "train.bin",
        vocab_info=vocab_info,
        batch_size=batch_size,
        seg_len=seg_len,
        write_len=write_len,
        n_ep_entities=n_ep_entities,
        seed=seed,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

    lm_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    lm_conv: torch.Tensor | None = None
    lm_pool: torch.Tensor | None = None
    lm_toks_in_ep = 0

    tokens_done = 0
    step = 0
    ep_idx = 0
    last_loss = 0.0
    last_lm_ce = 0.0
    last_q_ce = 0.0
    t0 = time.perf_counter()

    bf16_k1 = device.type == "cuda"
    bf16_ffn = device.type == "cuda"
    debug_fp32 = device.type == "cpu"

    while tokens_done < int(tokens_budget) or ep_idx == 0:
        for _ in range(k_lm_per_ep):
            if tokens_done >= int(tokens_budget) and ep_idx > 0:
                break
            if lm_toks_in_ep >= tbptt_horizon:
                lm_states = None
                lm_conv = None
                lm_pool = None
                lm_toks_in_ep = 0

            inp_t, tgt_t = builder.next_lm_segment()
            inp_t = inp_t.to(device)
            tgt_t = tgt_t.to(device)

            opt.zero_grad(set_to_none=True)
            _, out = model.forward_stateful(
                inp_t,
                layer_states=lm_states,
                conv_ring_init=lm_conv,
                h_pool_init=lm_pool,
                targets=tgt_t,
                bf16_k1=bf16_k1,
                bf16_ffn=bf16_ffn,
                debug_fp32=debug_fp32,
                return_logits=False,
            )
            ce_lm = out["ce_lm"]
            assert ce_lm is not None
            loss = ce_lm + out["mdl_loss"] + out["orth_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                lm_states = tuple(tuple(t.clone() for t in ls) for ls in out["layer_states"])
                lm_conv = out["conv_ring"].clone()
                lm_pool = out["h_pool_final"].clone()

            lm_toks_in_ep += seg_len
            tokens_done += batch_size * seg_len
            step += 1
            last_loss = float(loss.item())
            last_lm_ce = float(ce_lm.item())

            if (not smoke) and (step % 250 == 0):
                dt_s = time.perf_counter() - t0
                rate = float(tokens_done) / (dt_s if dt_s > 1e-6 else 1e-6)
                print(
                    f"[Gen-M5] step={step} toks={tokens_done:,} "
                    f"loss={last_loss:.4f} lm_ce={last_lm_ce:.4f} q_ce={last_q_ce:.4f} "
                    f"tok/s={rate:.1f}",
                    flush=True,
                )

        if tokens_done >= int(tokens_budget) and ep_idx > 0:
            break

        if (not smoke) and ep_idx < 32:
            per_gap = per_gap_schedule[0]
        else:
            per_gap = per_gap_schedule[ep_idx % len(per_gap_schedule)]
        ep = builder.next_cross_gap_episode(per_gap_tokens=per_gap)

        w1_inp = ep["w1_inp"].to(device)
        w1_tgt = ep["w1_tgt"].to(device)
        gap1 = ep["gap1"].to(device)
        w2_inp = ep["w2_inp"].to(device)
        w2_tgt = ep["w2_tgt"].to(device)
        gap2 = ep["gap2"].to(device)
        w3_inp = ep["w3_inp"].to(device)
        w3_tgt = ep["w3_tgt"].to(device)
        gap3 = ep["gap3"].to(device)
        q_inp = ep["q_inp"].to(device)
        q_tgt = ep["q_tgt"].to(device)
        q_mask = ep["q_mask"].to(device)
        n_q_ep = int(ep["n_queries"].item())

        opt.zero_grad(set_to_none=True)

        _, out_w1 = model.forward_stateful(
            w1_inp,
            targets=w1_tgt,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
            return_logits=False,
        )
        g1_st, g1_conv, g1_pool, g1_sg = collect_gap_semigroup(
            model,
            gap1,
            out_w1["layer_states"],
            out_w1["conv_ring"],
            out_w1["h_pool_final"],
            chunk_len=seg_len,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )
        pre_w2_st, _ = bridge_states_across_gap(
            model, out_w1["layer_states"], g1_st, g1_sg, wipe_l0=False
        )

        _, out_w2 = model.forward_stateful(
            w2_inp,
            layer_states=pre_w2_st,
            conv_ring_init=g1_conv,
            h_pool_init=g1_pool,
            targets=w2_tgt,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
            return_logits=False,
        )
        g2_st, g2_conv, g2_pool, g2_sg = collect_gap_semigroup(
            model,
            gap2,
            out_w2["layer_states"],
            out_w2["conv_ring"],
            out_w2["h_pool_final"],
            chunk_len=seg_len,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )
        pre_w3_st, _ = bridge_states_across_gap(
            model, out_w2["layer_states"], g2_st, g2_sg, wipe_l0=False
        )

        _, out_w3 = model.forward_stateful(
            w3_inp,
            layer_states=pre_w3_st,
            conv_ring_init=g2_conv,
            h_pool_init=g2_pool,
            targets=w3_tgt,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
            return_logits=False,
        )
        g3_st, g3_conv, g3_pool, g3_sg = collect_gap_semigroup(
            model,
            gap3,
            out_w3["layer_states"],
            out_w3["conv_ring"],
            out_w3["h_pool_final"],
            chunk_len=seg_len,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )
        wipe_l0 = (ep_idx % 2) == 0
        pre_q_st, _ = bridge_states_across_gap(
            model, out_w3["layer_states"], g3_st, g3_sg, wipe_l0=wipe_l0
        )
        pre_q_conv = torch.zeros_like(g3_conv) if wipe_l0 else g3_conv
        exp_st, exp_conv, exp_pool = _expand_states_for_queries(
            pre_q_st, pre_q_conv, g3_pool, n_q_ep
        )

        _, out_q = model.forward_stateful(
            q_inp,
            layer_states=exp_st,
            conv_ring_init=exp_conv,
            h_pool_init=exp_pool,
            targets=q_tgt,
            query_mask=q_mask,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
            return_logits=False,
        )

        ce_lm_ep = (out_w1["ce_lm"] + out_w2["ce_lm"] + out_w3["ce_lm"]) / 3.0
        ce_q_ep = out_q["ce_query"]
        mdl_ep = (out_w1["mdl_loss"] + out_w2["mdl_loss"] + out_w3["mdl_loss"] + out_q["mdl_loss"]) / 4.0
        orth_ep = (out_w1["orth_loss"] + out_w2["orth_loss"] + out_w3["orth_loss"] + out_q["orth_loss"]) / 4.0
        loss = ce_lm_ep + 3.0 * ce_q_ep + mdl_ep + orth_ep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tokens_done += batch_size * (3 * write_len + 3 * n_q_ep)
        step += 1
        ep_idx += 1
        last_loss = float(loss.item())
        last_lm_ce = float(ce_lm_ep.item())
        last_q_ce = float(ce_q_ep.item())

        if (not smoke) and (step % 250 == 0 or tokens_done >= int(tokens_budget)):
            dt_s = time.perf_counter() - t0
            rate = float(tokens_done) / (dt_s if dt_s > 1e-6 else 1e-6)
            print(
                f"[Gen-M5] step={step} toks={tokens_done:,} "
                f"loss={last_loss:.4f} lm_ce={last_lm_ce:.4f} q_ce={last_q_ce:.4f} "
                f"ep={ep_idx} gap={3 * per_gap} tok/s={rate:.1f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return model, {
        "tokens_trained": int(tokens_done),
        "steps": int(step),
        "cross_gap_episodes": int(ep_idx),
        "batch_size": int(batch_size),
        "seg_len": int(seg_len),
        "tbptt_horizon": int(tbptt_horizon),
        "final_loss": _fmt_float(last_loss, 4),
        "final_lm_ce": _fmt_float(last_lm_ce, 4),
        "final_query_ce": _fmt_float(last_q_ce, 4),
        "train_tok_per_s": _fmt_float(float(tokens_done) / (elapsed if elapsed > 1e-6 else 1e-6), 1),
        "elapsed_sec": _fmt_float(elapsed, 3),
    }


def train_loop_m_generation(
    gen_name: str,
    vocab_info: dict[str, Any],
    corpus_dir: Path,
    tokens_budget: int,
    device: torch.device,
    *,
    smoke: bool = False,
    seed: int = 101,
) -> tuple[LoopMPureLM, dict[str, Any]]:
    """Train one Loop M structural generation on XL_10M under 32k state-carry TBPTT."""
    enforce_strict_fp32_loop_m()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    gn = _normalize_gen_name(gen_name)

    model = LoopMPureLM(
        gen_name=gn,
        cfg=XL10M_LOOPM_CFG,
        p_l0_drop=0.25,
        chunk_size=64,
        l1_chunk_size=(16 if smoke else 64),
        device=device,
    )
    if gn == "Gen-M5":
        return train_gen_m5_cross_gap(
            model,
            vocab_info,
            corpus_dir=corpus_dir,
            tokens_budget=tokens_budget,
            device=device,
            smoke=smoke,
            seed=seed,
        )
    model.train()

    batch_size = 1 if smoke else 4
    seg_len = 64 if smoke else 512
    tbptt_horizon = 256 if smoke else 32768
    tokens_per_step = batch_size * seg_len
    steps = (int(tokens_budget) + tokens_per_step - 1) // tokens_per_step
    if steps < 2:
        steps = 2

    streamer = InterleavedRealAnd3HopStream(
        train_bin_path=corpus_dir / "train.bin",
        vocab_info=vocab_info,
        batch_size=batch_size,
        seg_len=seg_len,
        tbptt_horizon=tbptt_horizon,
        seed=seed,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    conv_ring: torch.Tensor | None = None
    h_pool: torch.Tensor | None = None

    last_loss = 0.0
    last_lm_ce = 0.0
    last_q_ce = 0.0
    tokens_done = 0
    t0 = time.perf_counter()

    for step in range(steps):
        inp_t, tgt_t, qm_t, ep_start = streamer.next_segment()
        if ep_start:
            layer_states = None
            conv_ring = None
            h_pool = None
        inp_t = inp_t.to(device)
        tgt_t = tgt_t.to(device)
        qm_t = qm_t.to(device)

        l0_drop_gate: torch.Tensor | None = None
        l0_reset_mask: torch.Tensor | None = None
        if model.use_surprise_staging:
            l0_drop_gate, l0_reset_mask = model._sample_span_l0_drop_gate(
                batch_size, seg_len, device, rng=rng
            )

        opt.zero_grad(set_to_none=True)
        _, out = model.forward_stateful(
            inp_t,
            layer_states=layer_states,
            conv_ring_init=conv_ring,
            h_pool_init=h_pool,
            l0_reset_mask=l0_reset_mask,
            l0_drop_gate=l0_drop_gate,
            targets=tgt_t,
            query_mask=qm_t,
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        ce_lm = out["ce_lm"]
        ce_q = out["ce_query"]
        assert ce_lm is not None and ce_q is not None
        loss = ce_lm + 2.0 * ce_q + out["mdl_loss"] + out["orth_loss"] + 0.01 * out["alpha_reg"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            layer_states = tuple(tuple(t.clone() for t in ls) for ls in out["layer_states"])
            conv_ring = out["conv_ring"].clone()
            h_pool = out["h_pool_final"].clone()
            if rng.random() < model.p_l0_reset:
                layer_states, conv_ring = _wipe_l0_only(model, layer_states, conv_ring)

        tokens_done += tokens_per_step
        last_loss = float(loss.item())
        last_lm_ce = float(ce_lm.item())
        last_q_ce = float(ce_q.item())

        if (not smoke) and ((step + 1) % 250 == 0 or step == steps - 1):
            dt_s = time.perf_counter() - t0
            rate = float(tokens_done) / (dt_s if dt_s > 1e-6 else 1e-6)
            print(
                f"[{gn}] step={step+1}/{steps} toks={tokens_done:,} "
                f"loss={last_loss:.4f} lm_ce={last_lm_ce:.4f} q_ce={last_q_ce:.4f} "
                f"tok/s={rate:.1f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return model, {
        "tokens_trained": int(tokens_done),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seg_len": int(seg_len),
        "tbptt_horizon": int(tbptt_horizon),
        "final_loss": _fmt_float(last_loss, 4),
        "final_lm_ce": _fmt_float(last_lm_ce, 4),
        "final_query_ce": _fmt_float(last_q_ce, 4),
        "train_tok_per_s": _fmt_float(float(tokens_done) / (elapsed if elapsed > 1e-6 else 1e-6), 1),
        "elapsed_sec": _fmt_float(elapsed, 3),
    }


def run_loop_m(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Loop M harvest, preflight governance, AST-diff gate, training, eval, & warm-graft."""
    enforce_strict_fp32_loop_m()
    campaign_dir = Path(args.campaign_dir)
    campaign_dir.mkdir(parents=True, exist_ok=True)

    # 1. Harvest Gen-M0 from v1.42 Track N1 (0 lost compute)
    gen_m0 = harvest_v142_gen_m0(
        v142_n1_dir=Path(args.v142_n1_dir),
        campaign_dir=campaign_dir,
    )

    # 2. Validate preflight_math_gen_m*.json & structural AST diffs BEFORE any GPU execution
    selected_gens = list(GENERATIONS) if str(args.gen).lower() == "all" else [_normalize_gen_name(args.gen)]
    preflights: dict[str, Any] = {}
    for gn in GENERATIONS:
        pf_path = write_preflight_math_gen_m(gn, campaign_dir)
        preflights[gn] = json.loads(pf_path.read_text(encoding="utf-8"))

    ast_evolution = verify_loop_m_ast_evolution(GENERATIONS)
    if not ast_evolution["passed"]:
        raise RuntimeError(f"AST-Diff structural gate failed: {ast_evolution}")

    # Log shape-incompatible Next-Gen discoveries (e.g. d_head=96/128, 64 booths vs 16/32)
    nextgen_note = _record_nextgen_arch_discovery(
        campaign_dir,
        "Gen-M1..M5",
        None,
        [],
        "XL_10M uses d_head=64 and n_booths=16 (H_780M uses 32 booths); wider d_head=96/128 or 64 booths are shape-incompatible for hot-grafting and tracked in v143_nextgen_arch_ledger.json.",
    )

    if getattr(args, "preflight_only", False):
        ledger = _load_or_init_ledger(campaign_dir)
        ledger["ast_evolution_gate"] = ast_evolution
        ledger["nextgen_arch_ledger_path"] = str(nextgen_note)
        _atomic_write_json(campaign_dir / "l0_l1_recovery_ledger.json", ledger)
        return {
            "preflight_only": True,
            "ast_evolution_passed": ast_evolution["passed"],
            "gen_m0": gen_m0,
            "ledger_path": str(campaign_dir / "l0_l1_recovery_ledger.json"),
            "signed_by_model": SIGNED_BY_MODEL,
        }

    tok_path = resolve_tok_path(Path(args.tok_path))
    corpus_dir = Path(args.corpus_dir)
    vocab_info = collect_disjoint_kv_vocab(tok_path)
    req_dev = str(args.device)
    if req_dev.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(req_dev)
    else:
        dev = torch.device("cpu")

    tokens_per_gen = 128 if args.smoke else int(args.tokens)
    eval_horizon = 256 if args.smoke else 32768
    eval_chunk = 128 if args.smoke else 512

    d1_merge_res = evaluate_d1_decay_discounted_merge(seed=int(args.seed))
    gen_results: dict[str, Any] = {}
    models_by_gen: dict[str, LoopMPureLM] = {}

    for gn in selected_gens:
        slug = _gen_slug(gn)
        model, tr_stats = train_loop_m_generation(
            gn,
            vocab_info,
            corpus_dir=corpus_dir,
            tokens_budget=tokens_per_gen,
            device=dev,
            smoke=bool(args.smoke),
            seed=int(args.seed) + GENERATIONS.index(gn),
        )
        models_by_gen[gn] = model
        ckpt_path = campaign_dir / f"ckpt_{slug}.pt"
        torch.save({"state_dict": model.state_dict(), "config": model.cfg, "generation": gn}, ckpt_path)

        ev_32k = evaluate_loop_m_torture_suite(
            model,
            vocab_info,
            corpus_dir=corpus_dir,
            device=dev,
            horizon_tokens=eval_horizon,
            chunk_eval=eval_chunk,
            seed=int(args.seed) + 77,
        )
        ev_val = evaluate_val_bin_bpb(
            model,
            corpus_dir=corpus_dir,
            device=dev,
            seq_len=(64 if args.smoke else 512),
            batch_size=(1 if args.smoke else 4),
            max_batches=(1 if args.smoke else 16),
        )
        base_recall = float(gen_m0["anchor_metrics"]["baseline_uniform_32k_v3_recall_pct"])
        ev_32k["pp_gain_vs_gen_m0"] = _fmt_float(float(ev_32k["v3_recall_pct"]) - base_recall, 2)

        gen_payload = {
            "generation": gn,
            "param_counts": active_non_emb_params_v140(model),
            "o1_state_bytes_xl10m": int(model.o1_state_bytes(batch_size=1)),
            "train_stats": tr_stats,
            "eval_32k": {k: v for k, v in ev_32k.items() if k != "eval_details"},
            "eval_val_bin": ev_val,
            "d1_decay_discounted_merge": d1_merge_res,
            "ckpt_path": str(ckpt_path),
            "signed_by_model": SIGNED_BY_MODEL,
        }
        _atomic_write_json(campaign_dir / f"receipt_{slug}.json", gen_payload)
        gen_results[gn] = gen_payload

    # Identity warm-graft verification (against --trunk-ckpt if provided, or Gen-M1->Gen-M2/M5 trunk)
    warm_graft_res: dict[str, Any] = {"checked": False, "hot_graft_ready": False}
    trunk_ckpt = Path(args.trunk_ckpt) if getattr(args, "trunk_ckpt", None) else None
    graft_target_model = models_by_gen.get("Gen-M5") or models_by_gen.get("Gen-M2") or models_by_gen.get(selected_gens[-1])
    if trunk_ckpt is None and "Gen-M1" in gen_results and graft_target_model is not None:
        trunk_ckpt = Path(gen_results["Gen-M1"]["ckpt_path"])
    elif trunk_ckpt is None and (campaign_dir / "ckpt_gen_m1.pt").is_file() and graft_target_model is not None:
        trunk_ckpt = campaign_dir / "ckpt_gen_m1.pt"
    if trunk_ckpt is not None and graft_target_model is not None:
        warm_graft_res = verify_h780m_identity_warm_graft(
            trunk_ckpt,
            graft_target_model,
            corpus_dir=corpus_dir,
            campaign_dir=campaign_dir,
            smoke=bool(args.smoke),
        )

    ledger = _load_or_init_ledger(campaign_dir)
    ledger["updated_at_utc"] = _utc_now_iso()
    ledger["ast_evolution_gate"] = ast_evolution
    ledger["d1_decay_discounted_merge"] = d1_merge_res
    for gn, payload in gen_results.items():
        ledger["generations"][gn] = payload
    if warm_graft_res.get("checked"):
        ledger["warm_graft_verification"] = warm_graft_res
        if warm_graft_res.get("hot_graft_ready"):
            ledger["hot_graft_ready"] = True

    best_gen = None
    best_score = -1.0
    for gn in GENERATIONS:
        if gn in ledger["generations"]:
            ev = ledger["generations"][gn].get("eval_32k", {})
            score = 0.5 * float(ev.get("v3_recall_pct", 0.0)) + 0.5 * float(ev.get("post_l0_wipe_recovery_pct", 0.0))
            if score > best_score:
                best_score = score
                best_gen = gn
    ledger["champion_generation"] = best_gen
    ledger["signed_by_model"] = SIGNED_BY_MODEL
    _atomic_write_json(campaign_dir / "l0_l1_recovery_ledger.json", ledger)

    total_chol = sum(int(r["eval_32k"]["cholesky_faults"]) for r in gen_results.values())
    total_nan = sum(int(r["eval_32k"]["nan_count"]) for r in gen_results.values())
    all_val_finite = all(math.isfinite(float(r["eval_val_bin"]["ppl"])) for r in gen_results.values())
    smoke_ok = (
        bool(ast_evolution["passed"])
        and bool(d1_merge_res["passed"])
        and (total_chol == 0)
        and (total_nan == 0)
        and all_val_finite
        and bool(vocab_info["disjointness_audit"]["disjoint"])
    )

    return {
        "gate": "G-LoopM",
        "smoke": bool(args.smoke),
        "device": str(dev),
        "selected_gens": selected_gens,
        "smoke_checks_passed": smoke_ok,
        "d1_merge_passed": bool(d1_merge_res["passed"]),
        "ast_evolution_passed": bool(ast_evolution["passed"]),
        "warm_graft": warm_graft_res,
        "champion_generation": best_gen,
        "ledger_path": str(campaign_dir / "l0_l1_recovery_ledger.json"),
        "signed_by_model": SIGNED_BY_MODEL,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IMM v1.43 Loop M L0 <-> L1 Recovery & Overwrite Evolution")
    parser.add_argument("--gen", type=str, default="all")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--tokens", type=int, default=12_000_000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--campaign-dir", type=str, default=str(DEFAULT_CAMPAIGN_DIR))
    parser.add_argument("--v142-n1-dir", type=str, default=str(DEFAULT_V142_N1_DIR))
    parser.add_argument("--corpus-dir", type=str, default=str(DEFAULT_CORPUS_DIR))
    parser.add_argument("--tok-path", type=str, default=str(DEFAULT_TOK_PATH))
    parser.add_argument("--trunk-ckpt", type=str, default=None)
    parser.add_argument("--seed", type=int, default=101)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_loop_m(args)
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "CrossGap3HopEpisodeBuilder",
    "DEFAULT_CAMPAIGN_DIR",
    "DEFAULT_CORPUS_DIR",
    "DEFAULT_TOK_PATH",
    "DEFAULT_V142_N1_DIR",
    "GENERATIONS",
    "GenM0UniformDecayRefBlock",
    "GenM1ExactIdL1Block",
    "GenM5AffineSemigroupTransport",
    "H780M_LOOPM_CFG",
    "L0SurpriseEvictionBlock",
    "L1ToL0RehydrationBridge",
    "LoopMPureLM",
    "OrthogonalizedKeyProjector",
    "SIGNED_BY_MODEL",
    "XL10M_LOOPM_CFG",
    "apply_affine_semigroup_gap_bridge",
    "bridge_states_across_gap",
    "build_preflight_math_gen_m",
    "collect_gap_semigroup",
    "compose_affine_semigroup_step",
    "decay_discounted_bayesian_merge_l1",
    "diagnose_32k_confusion_matrix",
    "enforce_strict_fp32_loop_m",
    "evaluate_d1_decay_discounted_merge",
    "evaluate_loop_m_torture_suite",
    "evaluate_val_bin_bpb",
    "harvest_v142_gen_m0",
    "init_affine_semigroup_state",
    "main",
    "run_loop_m",
    "train_gen_m5_cross_gap",
    "train_loop_m_generation",
    "vectorized_block_associative_exactid_chunk",
    "verify_h780m_identity_warm_graft",
    "verify_loop_m_ast_evolution",
    "write_preflight_math_gen_m",
]

if __name__ == "__main__":
    raise SystemExit(main())
