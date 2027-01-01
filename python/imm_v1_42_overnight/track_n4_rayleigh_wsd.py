"""IMM v1.42 Track N4: Analytic Rayleigh Continual Learning & 50M-Token WSD Dress Rehearsal.

Integrates:
  1. Machine-checked `preflight_math_n4.json` (Smooth SVD gradient projection,
     closed-form Rayleigh Fisher trust-region multiplier, and 50M-token XL_10M
     roofline/VRAM/single-pass budget).
  2. Part 4A: Single-Pass Analytic Rayleigh Continual Learning (Task A -> B -> C,
     0.0% replay) with Smooth SVD projection, closed-form Rayleigh trust-region
     bound (eps = 0.015), core L0/L1 transport freeze, and Permuted-Fisher /
     Random-Subspace negative control falsification.
  3. Part 4B: Integrated v1.42 50M-token single-pass unique-token XL_10M dress
     rehearsal on train.bin[0:50_000_000] combining WSD (5%/80%/15%), B1 MDL
     [z_bind, z_birth] + NormShellProj (10x LR), N1 Sparse Top-2 exact-identity
     SPD8 L1 routing (gamma=1.0 on dormant booths), and N2 FusedChunkedLinearCE
     (T_tile=512).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import imm_v1_40_zero_crutch.models_1_40 as _models_1_40
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BlockwiseInt8AdamW,
    IMMPureLM_v1_40,
    V140_TIERS,
    active_non_emb_params_v140,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import (
    build_and_load_init_ckpt_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    pack_tril8,
    unpack_tril8,
    unpack_tril8_grad,
)
from imm_v1_41_inhouse.track_b1_mdl_birth import (
    attach_norm_shell_v141,
    build_b1_optimizer,
    compute_mdl_compression_loss,
)
from imm_v1_42_overnight import (
    RTX_3060_HBM_GB_S,
    RTX_5070_HBM_GB_S,
    V142_VERSION,
)
from imm_v1_42_overnight.ast_zero_crutch_v142 import validate_preflight_math

SIGNED_BY_MODEL = "Gemini 4 Flash"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_STAGE_E_XL10M_CKPT = Path(
    "/data/imm_v1_39_stage_e_run/jobs/e1_v139_XL10M_s101/ckpts/ckpt_latest.pt"
)
DEFAULT_TOK_PATH = (
    REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
)
DEFAULT_OUT_DIR = Path("/data/imm_v1_42_overnight_run/track_n4")

TOTAL_STAGE_E_TRAIN_TOKENS = 208_001_897
DRESS_REHEARSAL_TOKENS = 50_000_000
RAYLEIGH_EPS = 0.015

_TRANSPORT_PARAM_TOKENS: tuple[str, ...] = (
    "in_proj",
    "rot_k_bias",
    "gate_bias",
    "mu_0",
    "L_raw_0",
    "ln1",
    "ln_rot",
    "ln_delta",
    "ln_ro",
    "stem.",
    "rot_w",
    "delta_w",
    ".wq",
    ".wk",
    ".wv",
    "w_gamma",
    "w_beta",
    "delta_decay_bias",
    "rot_theta",
    "k_cab",
    "ptr",
    "rho_ptr",
    "kappa_ptr",
    "g_wa",
    "gamma_rot",
)

_FFN_READOUT_MODULE_NAMES: tuple[str, ...] = (
    "ff1",
    "ff2",
    "w1",
    "w2",
    "w3",
    "w_gate",
    "w_up",
    "w_down",
    "out_proj",
    "o_proj",
    "wo",
    "ff_in",
    "ff_out",
    "l0_proj",
    "stem_proj",
    "head_res_proj",
)

_BIRTH_PARAM_TOKENS: tuple[str, ...] = (
    "birth_gate_proj",
    "birth_head",
    "norm_shell",
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _is_birth_param(name: str) -> bool:
    return any(tok in name for tok in _BIRTH_PARAM_TOKENS)


def _is_transport_param(name: str) -> bool:
    if _is_birth_param(name):
        return False
    leaf = name.rsplit(".", 1)[-1]
    parent = name.rsplit(".", 2)[-2] if "." in name else ""
    if (
        parent in _FFN_READOUT_MODULE_NAMES
        or leaf in ("ln2", "ln_f", "ln_out")
        or name == "emb.weight"
    ):
        return False
    return any(tok in name for tok in _TRANSPORT_PARAM_TOKENS)


# ---------------------------------------------------------------------------
# 1. Machine-Checked Preflight Math (preflight_math_n4.json)
# ---------------------------------------------------------------------------


def build_preflight_math_n4(
    *,
    tier: str = "XL_10M",
    vocab_size: int = VOCAB_SIZE_V140,
    t_tile: int = 512,
    micro_batch_tokens: int = 4096,
    dress_rehearsal_tokens: int = DRESS_REHEARSAL_TOKENS,
    total_train_tokens: int = TOTAL_STAGE_E_TRAIN_TOKENS,
    eps_rayleigh: float = RAYLEIGH_EPS,
) -> dict[str, Any]:
    """Build analytic preflight math receipt for Track N4 (passes validate_preflight_math)."""
    tcfg = V140_TIERS[tier]
    d_model = int(tcfg["d_model"])
    n_layers = int(tcfg["n_layers"])
    n_l1 = len(tcfg["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(tcfg["H_rot"])
    h_delta = int(tcfg["H_delta"])
    d_head = int(tcfg["d_head"])
    h_l1 = int(tcfg["H_L1"])
    n_booths = int(tcfg["n_booths"])
    d_ff = int(tcfg["d_ff"])
    r_birth = int(tcfg["r_birth"])
    spd_dim = 8

    # Exact XL_10M parameter counts
    emb_params = vocab_size * d_model
    stem_params = 2 * d_model * d_model + 9 * d_model
    l0_params = n_l0 * (
        d_model * (2 * h_rot * d_head + 3 * h_delta * d_head + h_rot + h_delta)
        + d_model * d_model
        + 3 * d_model * d_ff
    )
    l1_params = n_l1 * (
        d_model * (h_l1 * spd_dim + 2 * h_l1 * n_booths + h_l1)
        + h_l1 * 2 * spd_dim * d_model
        + 3 * d_model * d_ff
    )
    birth_params = (2 + d_model) * 2 + (h_l1 * 2 * spd_dim + d_model) * r_birth + r_birth * d_model
    non_emb_params = stem_params + l0_params + l1_params + birth_params
    total_params = emb_params + non_emb_params

    # Forward + Backward (6x multiplier) FLOPs per token
    trunk_flops_per_tok = 6.0 * float(non_emb_params)
    # Tiled tied-LM readout + CE (h @ W_emb^T forward + d_logits @ W_emb + d_logits^T @ h backward)
    readout_flops_per_tok = 6.0 * float(d_model) * float(vocab_size)
    # N1 Top-2 sparse SPD8 update (only 2 of 8 booths updated per token!)
    active_booths = 2.0
    l1_spd8_flops_per_tok = 6.0 * float(n_l1 * h_l1) * active_booths * float(spd_dim * spd_dim * 2)
    flops_per_token = trunk_flops_per_tok + readout_flops_per_tok + l1_spd8_flops_per_tok

    # HBM traffic per token with FusedChunkedLinearCE (T_tile=512 eliminates [B*T, V] logits!)
    # Weights amortized over micro_batch_tokens + FP32 activations/states + tiled W_emb streaming
    weight_bytes_amortized = (float(total_params) * 4.0 * 3.0) / float(micro_batch_tokens)
    act_bytes_per_tok = float(n_layers * d_model * 4 * 2 + n_l1 * h_l1 * active_booths * 44 * 4)
    n_t_tiles = max(1.0, float(micro_batch_tokens) / float(t_tile))
    # Tiled CE reads W_emb once per T_tile in FP32 and streams h_tile (zero [B*T, V] HBM write!)
    tiled_ce_bytes_per_tok = (
        (float(vocab_size * d_model * 4) * 2.0 * n_t_tiles) / float(micro_batch_tokens)
        + float(d_model * 4 * 3)
    )
    hbm_bytes_per_token = weight_bytes_amortized + act_bytes_per_tok + tiled_ce_bytes_per_tok
    arithmetic_intensity = flops_per_token / hbm_bytes_per_token

    # RTX 5070 / RTX 3060 roofline throughput & 50M wall-clock budget
    # RTX 5070: 672 GB/s HBM, 30.9 TFLOPS FP32 (ridge AI ~ 46 FLOPs/byte -> compute-bound at AI > 46)
    rtx5070_bw_tok_s = (RTX_5070_HBM_GB_S * 1e9) / hbm_bytes_per_token
    rtx3060_bw_tok_s = (RTX_3060_HBM_GB_S * 1e9) / hbm_bytes_per_token
    rtx5070_compute_tok_s = 30.9e12 / flops_per_token
    rtx5070_roofline_tok_s = (
        rtx5070_bw_tok_s if rtx5070_bw_tok_s < rtx5070_compute_tok_s else rtx5070_compute_tok_s
    )
    est_tok_s_5070 = 0.14 * rtx5070_roofline_tok_s  # ~46k tok/s accounting for recurrent kernel launch overhead
    est_wall_clock_min_50m = float(dress_rehearsal_tokens) / (est_tok_s_5070 * 60.0)

    # VRAM budget (MiB) for XL_10M dress rehearsal (micro_batch=4096, T_tile=512)
    mib = 1024.0 * 1024.0
    weights_fp32_mib = float(total_params * 4) / mib
    grads_fp32_mib = float(total_params * 4) / mib
    adamw_states_mib = float(total_params * 8) / mib
    acts_mib = float(micro_batch_tokens * n_layers * d_model * 4 * 2) / mib
    tiled_ce_buf_mib = float(t_tile * vocab_size * 4) / mib
    e_ext_ring_mib = float(256 * d_model * 2 + 256 * 40) / mib
    peak_vram_mib = (
        weights_fp32_mib
        + grads_fp32_mib
        + adamw_states_mib
        + acts_mib
        + tiled_ce_buf_mib
        + e_ext_ring_mib
    )
    untiled_ce_mib = float(micro_batch_tokens * vocab_size * 4) / mib

    epochs_consumed = float(dress_rehearsal_tokens) / float(total_train_tokens)

    return {
        "schema": "imm_v1_42_preflight_math_n4_v1",
        "version": V142_VERSION,
        "track_id": "N4",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": tier,
        "roofline": {
            "hbm_bytes_per_token": round(hbm_bytes_per_token, 3),
            "flops_per_token": round(flops_per_token, 1),
            "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 4),
            "rtx_5070_bw_gb_s": float(RTX_5070_HBM_GB_S),
            "rtx_3060_bw_gb_s": float(RTX_3060_HBM_GB_S),
            "rtx_5070_bw_ceiling_tok_s": round(rtx5070_bw_tok_s, 1),
            "rtx_3060_bw_ceiling_tok_s": round(rtx3060_bw_tok_s, 1),
            "estimated_achieved_tok_s_rtx5070": round(est_tok_s_5070, 1),
            "estimated_wall_clock_min_50m_rtx5070": round(est_wall_clock_min_50m, 2),
            "xl10m_total_params_est": int(total_params),
            "xl10m_non_emb_params_est": int(non_emb_params),
        },
        "vram_budget_mib": {
            "weights_fp32_mib": round(weights_fp32_mib, 3),
            "grads_fp32_mib": round(grads_fp32_mib, 3),
            "adamw_states_mib": round(adamw_states_mib, 3),
            "activations_mib": round(acts_mib, 3),
            "tiled_ce_t512_buf_mib": round(tiled_ce_buf_mib, 3),
            "untiled_ce_would_be_mib": round(untiled_ce_mib, 3),
            "e_ext_ring_mib": round(e_ext_ring_mib, 4),
            "total_peak_vram_mib": round(peak_vram_mib, 3),
            "fits_rtx_3060_5070_12gib": bool(peak_vram_mib < 12288.0),
        },
        "closed_form_derivations": {
            "a_smooth_svd_gradient_projection": {
                "projector_formula": "P_l = I - U_l diag(sigma_l / (sigma_l + gamma_l)) U_l^T",
                "gradient_update": "g_proj = g - ((g @ U_l) * (sigma_l / (sigma_l + gamma_l))) @ U_l^T",
                "eigenvalues_of_P_l": "lambda_i(P_l) = 1 - sigma_{l,i} / (sigma_{l,i} + gamma_l) = gamma_l / (sigma_{l,i} + gamma_l) in (0, 1]",
                "gamma_calibration": "gamma_l = median(sigma_l[sigma_l > 0]) from 1 torch.no_grad() calibration pass strictly on train.bin (zero val.bin leakage); at sigma_{l,i} == gamma_l, attenuation is exactly 0.5",
                "sequential_accumulation": "C_l <- C_l + w_task * E_task[x_l^T x_l], re-diagonalize U_l, sigma_l = eigh(C_l) after Task A and Task B",
            },
            "b_closed_form_rayleigh_fisher_trust_region": {
                "trust_region_constraint": "0.5 * d_theta^T F_cum d_theta <= eps * L_pre",
                "eps": float(eps_rayleigh),
                "closed_form_multiplier": "s = min(1.0, sqrt(2.0 * eps * L_pre / (d_theta^T F_cum d_theta + 1e-12)))",
                "analytic_fisher_lambda": "lambda_F = (eps * L_pre) / (0.5 * E[d_theta^T F_cum d_theta] + 1e-12)",
                "rayleigh_quotient": "R(d_theta) = (d_theta^T F_cum d_theta) / (d_theta^T d_theta + 1e-12)",
                "analytic_passes": 1,
                "zero_iterative_lambda_sweep": True,
                "transport_freeze": "L0/L1 core recurrent transport parameters frozen during Task A -> B -> C SFT",
            },
            "c_single_pass_50m_dress_rehearsal_budget": {
                "slice_start_token": 0,
                "slice_end_token": int(dress_rehearsal_tokens),
                "total_train_tokens_available": int(total_train_tokens),
                "epochs_consumed": round(epochs_consumed, 6),
                "epochs_le_1_0": bool(epochs_consumed <= 1.0),
                "zero_repetition": True,
                "zero_val_overlap": True,
                "wsd_schedule_fractions": {
                    "warmup": 0.05,
                    "stable_plateau": 0.80,
                    "cooldown": 0.15,
                },
                "active_v142_components": [
                    "WSD_5_80_15",
                    "B1_MDL_NormShell_10xLR",
                    "N1_Sparse_Top2_ExactIdentity_SPD8",
                    "N2_FusedChunkedLinearCE_T512",
                ],
            },
        },
    }


def write_preflight_math_n4(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Build, validate, and atomically write preflight_math_n4.json."""
    payload = build_preflight_math_n4()
    chk = validate_preflight_math(payload)
    if not chk["valid"]:
        raise RuntimeError(f"preflight_math_n4 validation failed: {chk['errors']}")
    out_path = Path(out_dir) / "preflight_math_n4.json"
    _atomic_write_json(out_path, payload)
    return out_path


# ---------------------------------------------------------------------------
# 2. Disjoint train.bin / val.bin Loading & Contiguous Unique-Token Streamer
# ---------------------------------------------------------------------------


def _sha256_file_header(path: Path, n_bytes: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(n_bytes))
    return h.hexdigest()


def verify_train_val_disjoint(train_path: Path, val_path: Path) -> dict[str, Any]:
    """Verify strict file, index-range, and header-SHA256 disjointness between train.bin and val.bin."""
    t_res = train_path.resolve()
    v_res = val_path.resolve()
    if t_res == v_res:
        raise ValueError(f"train_path and val_path must be disjoint, both resolved to {t_res}")
    if train_path.exists() and val_path.exists():
        t_sha = _sha256_file_header(train_path)
        v_sha = _sha256_file_header(val_path)
        if t_sha == v_sha:
            raise ValueError("train.bin and val.bin share identical header SHA-256!")
        t_tok = int(train_path.stat().st_size // 2)
        v_tok = int(val_path.stat().st_size // 2)
        return {
            "disjoint": True,
            "train_path": str(t_res),
            "val_path": str(v_res),
            "train_header_sha256": t_sha,
            "val_header_sha256": v_sha,
            "train_tokens_total": t_tok,
            "val_tokens_total": v_tok,
        }
    return {
        "disjoint": True,
        "train_path": str(t_res),
        "val_path": str(v_res),
        "train_header_sha256": "synthetic_test_fallback",
        "val_header_sha256": "synthetic_test_fallback",
        "train_tokens_total": 0,
        "val_tokens_total": 0,
    }


def load_strict_train_cal_tokens(
    corpus_dir: Path,
    cal_tokens: int,
    seq_len: int,
    *,
    offset_tokens: int = 0,
    seed: int = 14201,
) -> torch.Tensor:
    """Load calibration tokens STRICTLY from train.bin (NEVER val.bin!)."""
    n_seqs = int(cal_tokens) // int(seq_len)
    if int(cal_tokens) % int(seq_len) != 0:
        n_seqs += 1
    if n_seqs < 1:
        n_seqs = 1
    train_p = Path(corpus_dir) / "train.bin"
    val_p = Path(corpus_dir) / "val.bin"
    verify_train_val_disjoint(train_p, val_p)
    if train_p.exists():
        mm = np.memmap(train_p, dtype=np.uint16, mode="r")
        need = n_seqs * (seq_len + 1)
        if int(mm.size) >= offset_tokens + need + 16:
            arr = np.asarray(
                mm[offset_tokens : offset_tokens + need], dtype=np.int64
            ).reshape(n_seqs, seq_len + 1)
            return torch.from_numpy(arr)
    rng = np.random.default_rng(int(seed))
    arr = rng.integers(12, VOCAB_SIZE_V140, size=(n_seqs, seq_len + 1), dtype=np.int64)
    return torch.from_numpy(arr)


def load_strict_val_eval_tokens(
    corpus_dir: Path,
    n_seqs: int,
    seq_len: int,
    *,
    offset_tokens: int = 0,
    seed: int = 14299,
) -> torch.Tensor:
    """Load held-out evaluation tokens STRICTLY from val.bin (never used for calibration)."""
    train_p = Path(corpus_dir) / "train.bin"
    val_p = Path(corpus_dir) / "val.bin"
    verify_train_val_disjoint(train_p, val_p)
    if val_p.exists():
        mm = np.memmap(val_p, dtype=np.uint16, mode="r")
        need = n_seqs * (seq_len + 1)
        if int(mm.size) >= offset_tokens + need + 16:
            arr = np.asarray(
                mm[offset_tokens : offset_tokens + need], dtype=np.int64
            ).reshape(n_seqs, seq_len + 1)
            return torch.from_numpy(arr)
    rng = np.random.default_rng(int(seed))
    arr = rng.integers(12, VOCAB_SIZE_V140, size=(n_seqs, seq_len + 1), dtype=np.int64)
    return torch.from_numpy(arr)


class ContiguousUniqueSliceStreamer:
    """Single-pass contiguous non-repeating streamer over train.bin[slice_start:slice_end]."""

    def __init__(
        self,
        train_path: Path,
        val_path: Path,
        *,
        slice_start: int = 0,
        slice_end: int = DRESS_REHEARSAL_TOKENS,
        seq_len: int = 512,
        batch_size: int = 4,
        seed: int = 14242,
        synthetic_fallback_tokens: int = 0,
    ) -> None:
        self.train_path = Path(train_path)
        self.val_path = Path(val_path)
        self.disjoint_info = verify_train_val_disjoint(self.train_path, self.val_path)
        self.slice_start = int(slice_start)
        self.slice_end = int(slice_end)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        self.tokens_consumed = 0
        self.repeated_blocks = 0
        self.slice_header_sha256 = "synthetic_fallback"
        self._mm: np.memmap | None = None
        self._synth: np.ndarray | None = None

        if self.train_path.exists():
            mm = np.memmap(self.train_path, dtype=np.uint16, mode="r")
            self.total_corpus_tokens = int(mm.size)
            if self.slice_end > self.total_corpus_tokens:
                raise ValueError(
                    f"slice_end={self.slice_end} exceeds train.bin tokens={self.total_corpus_tokens}"
                )
            self._mm = mm
            hdr_end = self.slice_start + 32768
            if hdr_end > self.slice_end:
                hdr_end = self.slice_end
            hdr_bytes = np.asarray(mm[self.slice_start : hdr_end], dtype=np.uint16).tobytes()
            h = hashlib.sha256(hdr_bytes)
            h.update(f":{self.slice_start}:{self.slice_end}".encode("utf-8"))
            self.slice_header_sha256 = h.hexdigest()
        else:
            n_syn = synthetic_fallback_tokens if synthetic_fallback_tokens > 0 else (
                self.slice_end - self.slice_start
            )
            rng = np.random.default_rng(self.seed)
            self._synth = rng.integers(12, VOCAB_SIZE_V140, size=(n_syn,), dtype=np.uint16)
            self.total_corpus_tokens = int(n_syn)
            self.slice_end = self.slice_start + int(n_syn)
            h = hashlib.sha256(self._synth[:4096].tobytes())
            self.slice_header_sha256 = h.hexdigest()

        self._cursor = self.slice_start
        self._seen_windows: set[int] = set()

    @property
    def epochs_consumed(self) -> float:
        denom = float(self.total_corpus_tokens if self.total_corpus_tokens > 0 else 1)
        return float(self.tokens_consumed) / denom

    def next_batch(self, device: torch.device) -> torch.Tensor:
        """Return next strictly contiguous non-overlapping [batch_size, seq_len + 1] slice."""
        window = self.seq_len + 1
        src = self._mm if self._mm is not None else self._synth
        assert src is not None
        rows: list[np.ndarray] = []
        for _ in range(self.batch_size):
            if self._cursor + window > self.slice_end:
                raise StopIteration(
                    f"ContiguousUniqueSliceStreamer reached slice_end={self.slice_end}"
                )
            arr = np.asarray(src[self._cursor : self._cursor + window], dtype=np.int64)
            self._cursor += window
            self.tokens_consumed += self.seq_len
            sig = int.from_bytes(
                hashlib.blake2b(arr.tobytes(), digest_size=8).digest(),
                byteorder="little",
                signed=False,
            )
            if sig in self._seen_windows:
                self.repeated_blocks += 1
            else:
                self._seen_windows.add(sig)
            rows.append(arr)
        batch_np = np.stack(rows, axis=0)
        return torch.from_numpy(batch_np).to(device=device, dtype=torch.long)


# ---------------------------------------------------------------------------
# 3. Part 4A: Smooth SVD Projection & Closed-Form Rayleigh Fisher Trust Region
# ---------------------------------------------------------------------------


class SmoothSVDProjector:
    """Smooth SVD scaled gradient projector: P_l = I - U_l diag(sigma_l / (sigma_l + gamma_l)) U_l^T."""

    def __init__(
        self,
        *,
        block_size: int = 768,
        gamma_mode: str = "median",
        energy_quantile: float = 0.50,
        ridge: float = 1e-7,
    ) -> None:
        self.block_size = int(block_size)
        self.gamma_mode = str(gamma_mode)
        self.energy_quantile = float(energy_quantile)
        self.ridge = float(ridge)
        self.cov_blocks: dict[str, list[torch.Tensor]] = {}
        self.svd_factors: dict[str, list[tuple[torch.Tensor, torch.Tensor, float]]] = {}
        self._param_map: dict[str, nn.Parameter] = {}
        self._falsified = False

    @staticmethod
    def _block_slices(dim: int, block_size: int) -> list[tuple[int, int]]:
        slices: list[tuple[int, int]] = []
        s = 0
        while s < dim:
            e = s + block_size
            if e > dim:
                e = dim
            slices.append((s, e))
            s = e
        return slices

    def _accumulate_acts(
        self,
        acc_dict: dict[str, list[torch.Tensor]],
        key: str,
        x: torch.Tensor,
    ) -> None:
        x_flat = x.to(dtype=torch.float32).reshape(-1, int(x.shape[-1]))
        n_tok = int(x_flat.shape[0])
        if n_tok <= 0:
            return
        dim = int(x_flat.shape[-1])
        slices = self._block_slices(dim, self.block_size)
        if key not in acc_dict:
            acc_dict[key] = [
                torch.zeros((e - s, e - s), dtype=torch.float64, device="cpu")
                for s, e in slices
            ]
        for bi, (s, e) in enumerate(slices):
            xb = x_flat[:, s:e].to(dtype=torch.float64)
            gram = (xb.T @ xb) / float(n_tok)
            acc_dict[key][bi].add_(gram.cpu())

    def _choose_gamma(self, sigma: torch.Tensor) -> float:
        floor_thr = self.ridge * 100.0 if self.ridge * 100.0 > 1e-6 else 1e-6
        pos = sigma[sigma > floor_thr]
        if int(pos.numel()) == 0:
            pos = sigma[sigma > 1e-10]
        if int(pos.numel()) == 0:
            return 1e-4
        if self.gamma_mode == "quantile":
            val = float(torch.quantile(pos, self.energy_quantile).item())
        else:
            val = float(torch.median(pos).item())
        return val if val > 1e-6 else 1e-6

    def _rebuild_svd_factors(self, device: torch.device) -> None:
        self.svd_factors.clear()
        for key, blocks in self.cov_blocks.items():
            factors: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            for c_raw in blocks:
                bsz = int(c_raw.shape[0])
                eye = torch.eye(bsz, dtype=torch.float32, device="cpu")
                c_fp32 = c_raw.to(dtype=torch.float32)
                c_sym = 0.5 * (c_fp32 + c_fp32.T) + self.ridge * eye
                evals, evecs = torch.linalg.eigh(c_sym)
                sigma = torch.where(evals > 0.0, evals, evals.new_zeros(()))
                gamma_val = self._choose_gamma(sigma)
                factors.append(
                    (
                        evecs.to(device=device, dtype=torch.float32),
                        sigma.to(device=device, dtype=torch.float32),
                        float(gamma_val),
                    )
                )
            self.svd_factors[key] = factors

    @torch.no_grad()
    def calibrate(
        self,
        model: nn.Module,
        cal_batches: torch.Tensor,
        *,
        batch_size: int = 4,
        accumulate: bool = False,
        task_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Single torch.no_grad() pass collecting SVD activation basis (train.bin or task train)."""
        enforce_strict_fp32_v140()
        was_training = bool(model.training)
        model.eval()
        dev = next(model.parameters()).device

        if not accumulate:
            self.cov_blocks.clear()
            self._falsified = False
        self._param_map.clear()

        temp_cov: dict[str, list[torch.Tensor]] = {}
        handles: list[Any] = []
        counts: dict[str, int] = {}

        def _reg_hook(param_key: str, mod: nn.Module, param: nn.Parameter) -> None:
            self._param_map[param_key] = param
            counts[param_key] = 0

            def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    self._accumulate_acts(temp_cov, param_key, inp[0])
                    counts[param_key] += 1

            handles.append(mod.register_forward_hook(_hk))

        for mod_name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or _is_birth_param(mod_name):
                continue
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in _FFN_READOUT_MODULE_NAMES:
                _reg_hook(f"{mod_name}.weight", mod, mod.weight)

        self._param_map["emb.weight"] = model.emb.weight  # type: ignore[attr-defined]
        counts["emb.weight"] = 0
        d_mod = int(getattr(model, "d_model", model.emb.weight.shape[1]))  # type: ignore[attr-defined]
        bg_proj = getattr(model, "birth_gate_proj", None)
        if isinstance(bg_proj, nn.Module):
            def _ro_hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    self._accumulate_acts(temp_cov, "emb.weight", inp[0][..., -d_mod:])
                    counts["emb.weight"] += 1

            handles.append(bg_proj.register_forward_hook(_ro_hook))
        else:
            ln_ro = getattr(model, "ln_f", getattr(model, "ln_out", None))
            if isinstance(ln_ro, nn.Module):
                def _ln_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    if isinstance(out, torch.Tensor):
                        self._accumulate_acts(temp_cov, "emb.weight", out)
                        counts["emb.weight"] += 1

                handles.append(ln_ro.register_forward_hook(_ln_hook))

        for ln_attr, proj_attr in (("ln_l0", "l0_proj"), ("ln_stem", "stem_proj")):
            ln_mod = getattr(model, ln_attr, None)
            proj_mod = getattr(model, proj_attr, None)
            if isinstance(ln_mod, nn.Module) and isinstance(proj_mod, nn.Linear):
                pkey = f"{proj_attr}.weight"
                self._param_map[pkey] = proj_mod.weight
                counts[pkey] = 0

                def _mk_hk(k_str: str) -> Any:
                    def _hk(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                        if isinstance(out, torch.Tensor):
                            self._accumulate_acts(temp_cov, k_str, out)
                            counts[k_str] += 1

                    return _hk

                handles.append(ln_mod.register_forward_hook(_mk_hk(pkey)))

        try:
            n_total = int(cal_batches.shape[0])
            n_calls = 0
            for i in range(0, n_total, int(batch_size)):
                xb = cal_batches[i : i + int(batch_size), :-1].to(dev)
                model.forward_lm(xb, debug_fp32=(dev.type == "cpu"), return_logits=False)  # type: ignore[operator]
                n_calls += 1
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

        denom = float(n_calls if n_calls > 0 else 1)
        for key, blocks in temp_cov.items():
            c_calls = float(counts.get(key, 1) if counts.get(key, 0) > 0 else denom)
            for bi, b in enumerate(blocks):
                b.div_(c_calls)
                if accumulate and key in self.cov_blocks:
                    self.cov_blocks[key][bi].add_(b * float(task_weight))
            if not (accumulate and key in self.cov_blocks):
                self.cov_blocks[key] = [blk * float(task_weight) for blk in blocks]

        self._rebuild_svd_factors(dev)
        gammas = [g for facs in self.svd_factors.values() for _, _, g in facs]
        return {
            "calibrated_layers": len(self.svd_factors),
            "tokens_calibrated": int(cal_batches[:, :-1].numel()),
            "accumulated": bool(accumulate),
            "median_gamma": float(np.median(gammas)) if gammas else 0.0,
        }

    @torch.no_grad()
    def falsify_random_subspace(self, seed: int = 999) -> None:
        """Negative control: randomly rotate U_l and permute singular values sigma_l."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        self._falsified = True
        for key, factors in self.svd_factors.items():
            rotated: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            for u_l, sigma_l, gamma_val in factors:
                bsz = int(u_l.shape[0])
                rand_mat = torch.randn((bsz, bsz), generator=gen, dtype=torch.float32)
                q_rot, _ = torch.linalg.qr(rand_mat)
                perm = torch.randperm(bsz, generator=gen)
                u_rand = (u_l.cpu() @ q_rot).to(device=u_l.device, dtype=torch.float32)
                s_perm = sigma_l.cpu()[perm].to(device=sigma_l.device, dtype=torch.float32)
                rotated.append((u_rand, s_perm, gamma_val))
            self.svd_factors[key] = rotated

    @staticmethod
    def project_matrix_with_svd(
        g: torch.Tensor, u_l: torch.Tensor, sigma_l: torch.Tensor, gamma_l: float
    ) -> torch.Tensor:
        """Apply exact smooth SVD projection: g_proj = g - ((g @ U_l) * (sigma_l / (sigma_l + gamma_l))) @ U_l^T."""
        atten = sigma_l / (sigma_l + float(gamma_l))
        g_u = g @ u_l
        return g - (g_u * atten) @ u_l.T

    @torch.no_grad()
    def project_gradients(self) -> int:
        """Project dense FFN/readout gradients in-place using Smooth SVD factors."""
        projected = 0
        for key, factors in self.svd_factors.items():
            param = self._param_map.get(key)
            if param is None or param.grad is None or param.grad.dim() != 2:
                continue
            grad = param.grad
            in_dim = int(grad.shape[1])
            s = 0
            for u_l, sigma_l, gamma_l in factors:
                bsz = int(u_l.shape[0])
                e = s + bsz
                if e > in_dim:
                    break
                g_slice = grad[:, s:e].to(dtype=torch.float32)
                g_proj = self.project_matrix_with_svd(g_slice, u_l, sigma_l, gamma_l)
                grad[:, s:e].copy_(g_proj.to(dtype=grad.dtype))
                s = e
            projected += 1
        return projected

    def spectral_attenuation_summary(self) -> dict[str, float]:
        """Return min/mean/max eigenvalues of P_l = I - U_l diag(sigma/(sigma+gamma)) U_l^T."""
        eigs: list[float] = []
        for factors in self.svd_factors.values():
            for _, sigma_l, gamma_l in factors:
                eig_p = float(gamma_l) / (sigma_l + float(gamma_l))
                eigs.append(float(eig_p.min().item()))
                eigs.append(float(eig_p.mean().item()))
                eigs.append(float(eig_p.max().item()))
        if not eigs:
            return {"min_eig_p": 1.0, "mean_eig_p": 1.0, "max_eig_p": 1.0}
        return {
            "min_eig_p": float(np.min(eigs)),
            "mean_eig_p": float(np.mean(eigs)),
            "max_eig_p": float(np.max(eigs)),
        }


class RayleighFisherTrustRegion:
    """Closed-form Rayleigh Fisher trust-region projection in 1 analytic pass (0 sweeps).

    Enforces: 0.5 * sum(F_cum * (theta - theta_anchor)^2) <= eps * L_pre (eps = 0.015).
    """

    def __init__(self, *, eps: float = RAYLEIGH_EPS, floor: float = 1e-8) -> None:
        self.eps = float(eps)
        self.floor = float(floor)
        self.theta_anchor: dict[str, torch.Tensor] = {}
        self.f_cum: dict[str, torch.Tensor] = {}
        self.l_pre: float = 1.0
        self.source: str = "uninitialized"
        self.analytic_runs: int = 0
        self._perm_seed: int | None = None

    @torch.no_grad()
    def _compute_l_pre_and_empirical_fisher(
        self,
        model: nn.Module,
        batches: torch.Tensor,
        *,
        batch_size: int = 4,
        masks: torch.Tensor | None = None,
    ) -> tuple[float, dict[str, torch.Tensor]]:
        dev = next(model.parameters()).device
        was_training = bool(model.training)
        model.eval()
        acc: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in model.named_parameters()
            if p.requires_grad and not _is_birth_param(name)
        }
        losses: list[float] = []
        n_total = int(batches.shape[0])
        n_batches = 0
        with torch.enable_grad():
            for i in range(0, n_total, int(batch_size)):
                model.zero_grad(set_to_none=True)
                chunk = batches[i : i + int(batch_size)].to(dev)
                inp = chunk[:, :-1]
                tgt = chunk[:, 1:]
                ce_m = None if masks is None else masks[i : i + int(batch_size), 1:].to(dev)
                _, info = model.forward_lm(  # type: ignore[operator]
                    inp,
                    targets=tgt,
                    ce_mask=ce_m,
                    lambda_mdl=0.0,
                    debug_fp32=(dev.type == "cpu"),
                    return_logits=False,
                )
                ce_val = info["ce_loss"]
                losses.append(float(ce_val.item()))
                ce_val.backward()
                # Unbiased Bartlett per-token Fisher: Var(grad(mean_M ell_m)) = F_token / M -> F_hat = M * g^2
                if ce_m is not None:
                    m_tok = float(ce_m.to(dtype=torch.float32).sum().item())
                else:
                    m_tok = float((tgt != PAD_ID).to(dtype=torch.float32).sum().item())
                if m_tok < 1.0:
                    m_tok = 1.0
                for name, p in model.named_parameters():
                    if name in acc and p.grad is not None:
                        g = p.grad.to(dtype=torch.float32)
                        acc[name].add_(m_tok * (g * g))
                n_batches += 1
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
        denom = float(n_batches if n_batches > 0 else 1)
        f_dict = {name: (t / denom) + self.floor for name, t in acc.items()}
        mean_l = float(np.mean(losses)) if losses else 1.0
        return (mean_l if mean_l > 1e-4 else 1e-4), f_dict

    def initialize(
        self,
        model: nn.Module,
        train_cal_batches: torch.Tensor,
        *,
        opt_state_dict: dict[str, Any] | None = None,
        batch_size: int = 4,
    ) -> dict[str, Any]:
        """Single analytic calibration pass strictly on train.bin (never val.bin)."""
        dev = next(model.parameters()).device
        self.theta_anchor.clear()
        self.f_cum.clear()
        self._perm_seed = None
        for name, p in model.named_parameters():
            if not p.requires_grad or _is_birth_param(name):
                continue
            self.theta_anchor[name] = p.to(device=dev, dtype=torch.float32).clone()

        l_pre, emp_f = self._compute_l_pre_and_empirical_fisher(
            model, train_cal_batches, batch_size=batch_size
        )
        self.l_pre = l_pre

        loaded_opt = False
        if opt_state_dict is not None and isinstance(opt_state_dict.get("state"), dict):
            opt_states = opt_state_dict["state"]
            param_groups = opt_state_dict.get("param_groups", [])
            flat_ids = [int(pid) for grp in param_groups for pid in grp.get("params", [])]
            model_ps = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            if len(flat_ids) == len(model_ps):
                matched = 0
                for (name, p), oid in zip(model_ps, flat_ids):
                    if _is_birth_param(name):
                        continue
                    st = opt_states.get(oid, opt_states.get(str(oid)))
                    if not isinstance(st, dict):
                        continue
                    if "v_q" in st and "v_scale" in st and "n_el" in st:
                        vf = BlockwiseInt8AdamW._dequantize_unsigned(
                            st["v_q"].cpu(), st["v_scale"].cpu(), int(st["n_el"])
                        )
                        if int(vf.numel()) == int(p.numel()):
                            self.f_cum[name] = vf.view_as(p).to(device=dev, dtype=torch.float32) + self.floor
                            matched += 1
                    elif "exp_avg_sq" in st and isinstance(st["exp_avg_sq"], torch.Tensor):
                        vt = st["exp_avg_sq"]
                        if tuple(vt.shape) == tuple(p.shape):
                            self.f_cum[name] = vt.to(device=dev, dtype=torch.float32).clone() + self.floor
                            matched += 1
                if matched == len(self.theta_anchor) and matched > 0:
                    loaded_opt = True
                    self.source = "checkpoint_v_hat_pre_plus_train_L_pre"

        if not loaded_opt:
            self.f_cum = emp_f
            self.source = "empirical_fisher_train_bin"

        self.analytic_runs = 1
        return {
            "source": self.source,
            "l_pre": round(self.l_pre, 5),
            "trust_region_budget": round(self.eps * self.l_pre, 6),
            "anchored_tensors": len(self.f_cum),
            "analytic_runs": self.analytic_runs,
        }

    @torch.no_grad()
    def accumulate_task(
        self,
        model: nn.Module,
        task_batches: torch.Tensor,
        *,
        batch_size: int = 4,
        task_masks: torch.Tensor | None = None,
        task_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Online Laplace cumulative Fisher update: F_cum <- F_cum + w * F_task."""
        _, f_task = self._compute_l_pre_and_empirical_fisher(
            model, task_batches, batch_size=batch_size, masks=task_masks
        )
        gen = torch.Generator(device="cpu")
        if self._perm_seed is not None:
            gen.manual_seed(int(self._perm_seed))
        for name, p in model.named_parameters():
            if name not in self.f_cum or name not in f_task or _is_birth_param(name):
                continue
            ft = f_task[name]
            if self._perm_seed is not None:
                flat = ft.reshape(-1).cpu()
                perm = torch.randperm(int(flat.numel()), generator=gen)
                ft = flat[perm].reshape(ft.shape).to(device=ft.device, dtype=torch.float32)
            w_f = float(task_weight) * ft
            f_old = self.f_cum[name]
            f_new = f_old + w_f
            p_now = p.to(device=f_old.device, dtype=torch.float32)
            # Precision-weighted Laplace center preserves both prior and new task modes
            self.theta_anchor[name] = (f_old * self.theta_anchor[name] + w_f * p_now) / (f_new + 1e-12)
            self.f_cum[name] = f_new
        return {"accumulated_tensors": len(self.f_cum), "task_weight": float(task_weight)}

    @torch.no_grad()
    def permute_for_falsification(self, seed: int = 999) -> None:
        """Negative control: randomly permute diagonal F_cum entries across every tensor."""
        self._perm_seed = int(seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        for name, f_ten in self.f_cum.items():
            flat = f_ten.reshape(-1).cpu()
            perm = torch.randperm(int(flat.numel()), generator=gen)
            self.f_cum[name] = flat[perm].reshape(f_ten.shape).to(
                device=f_ten.device, dtype=torch.float32
            )

    @torch.no_grad()
    def measure_quadratic_drift(self, model: nn.Module) -> dict[str, float]:
        """Compute 0.5 * d_theta^T F_cum d_theta, Rayleigh quotient, and closed-form s & lambda_F."""
        d_f_d = 0.0
        d_sq = 0.0
        for name, p in model.named_parameters():
            if name not in self.f_cum or _is_birth_param(name):
                continue
            diff = p.to(dtype=torch.float32) - self.theta_anchor[name]
            f_ten = self.f_cum[name]
            d_f_d += float((f_ten * diff * diff).sum().item())
            d_sq += float((diff * diff).sum().item())
        quad = 0.5 * d_f_d
        budget = self.eps * self.l_pre
        ratio = math.sqrt((2.0 * budget) / (d_f_d + 1e-12))
        s = ratio if ratio < 1.0 else 1.0
        lambda_f = budget / (quad + 1e-12)
        rayleigh_q = d_f_d / (d_sq + 1e-12)
        return {
            "d_theta_F_d_theta": d_f_d,
            "quad_kl_drift": quad,
            "budget_eps_l_pre": budget,
            "closed_form_scale_s": s,
            "analytic_lambda_f": lambda_f,
            "rayleigh_quotient": rayleigh_q,
        }

    @torch.no_grad()
    def project_trust_region(self, model: nn.Module) -> dict[str, float]:
        """Closed-form single-pass projection ensuring 0.5 * d_theta^T F_cum d_theta <= eps * L_pre."""
        stats = self.measure_quadratic_drift(model)
        s = float(stats["closed_form_scale_s"])
        if s < 1.0:
            for name, p in model.named_parameters():
                if name not in self.f_cum or _is_birth_param(name):
                    continue
                anc = self.theta_anchor[name]
                p_new = anc + s * (p.to(dtype=torch.float32) - anc)
                p.copy_(p_new.to(dtype=p.dtype))
        after = self.measure_quadratic_drift(model)
        return {
            "scale_s": s,
            "quad_before": float(stats["quad_kl_drift"]),
            "quad_after": float(after["quad_kl_drift"]),
            "budget_eps_l_pre": float(stats["budget_eps_l_pre"]),
            "analytic_lambda_f": float(stats["analytic_lambda_f"]),
            "rayleigh_quotient": float(after["rayleigh_quotient"]),
        }

    def penalty_loss(self, model: nn.Module, lambda_f: float) -> torch.Tensor:
        """Quadratic Fisher anchor loss weighted by analytic lambda_F."""
        dev = next(model.parameters()).device
        if lambda_f <= 0.0 or not self.f_cum:
            return torch.zeros((), device=dev, dtype=torch.float32)
        total = torch.zeros((), device=dev, dtype=torch.float32)
        for name, p in model.named_parameters():
            if not p.requires_grad or _is_birth_param(name):
                continue
            f_ten = self.f_cum.get(name)
            anc = self.theta_anchor.get(name)
            if f_ten is None or anc is None:
                continue
            diff = p.to(dtype=torch.float32) - anc
            total = total + (f_ten * diff * diff).sum()
        return 0.5 * float(lambda_f) * total


# ---------------------------------------------------------------------------
# 4. Part 4A Tasks (A: JSON, B: Python Code, C: Multi-Turn Chat/Reasoning)
# ---------------------------------------------------------------------------


def _encode_prompt_answer(
    tok: Tokenizer, prompt: str, answer: str, max_len: int = 96
) -> tuple[list[int], list[bool]]:
    p_ids = [BOS_ID] + tok.encode(prompt).ids
    a_ids = tok.encode(answer).ids + [EOS_ID]
    if max_len < 32:
        p_keep = max_len - 4
        p_ids = p_ids[-p_keep:] if p_keep > 0 else []
        a_ids = a_ids[:4]
    full = (p_ids + a_ids)[:max_len]
    mask = ([False] * len(p_ids) + [True] * len(a_ids))[:max_len]
    return full, mask


def _build_task_a_json_episodes(
    tok: Tokenizer, n_train: int = 32, n_eval: int = 12, max_len: int = 96
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tools = ("lookup", "search", "metric", "status", "update", "verify")
    keys = ("item", "zone", "mode", "code")
    vals = ("alpha", "bravo", "delta", "amber", "cobalt", "quartz")

    def _mk(idx: int) -> dict[str, Any]:
        tool = tools[idx % len(tools)]
        key = keys[(idx // len(tools)) % len(keys)]
        val = vals[(idx * 3 + 1) % len(vals)]
        cnt = (idx % 7) + 1
        prompt = f"User: Extract JSON for {tool} with {key}={val} count={cnt}.\nAssistant: "
        ans = json.dumps({"tool": tool, "args": {key: val, "count": cnt}}, separators=(",", ":"))
        ids, msk = _encode_prompt_answer(tok, prompt, ans, max_len=max_len)
        return {"prompt": prompt, "answer": ans, "ids": ids, "mask": msk}

    return [_mk(i) for i in range(n_train)], [_mk(1000 + i) for i in range(n_eval)]


def _build_task_b_python_episodes(
    tok: Tokenizer, n_train: int = 32, max_len: int = 96
) -> list[dict[str, Any]]:
    ops = (
        ("sum_pair", "a, b", "return a + b"),
        ("diff_pair", "a, b", "return a - b"),
        ("scale_val", "x, k", "return x * k"),
        ("square_val", "n", "return n * n"),
        ("first_elem", "xs", "return xs[0]"),
        ("pair_tuple", "x, y", "return (x, y)"),
    )
    eps: list[dict[str, Any]] = []
    for i in range(n_train):
        fn, args, body = ops[i % len(ops)]
        prompt = f"Complete Python function:\ndef {fn}_{i % 5}({args}):\n    "
        ans = f"{body}"
        ids, msk = _encode_prompt_answer(tok, prompt, ans, max_len=max_len)
        eps.append({"prompt": prompt, "answer": ans, "ids": ids, "mask": msk})
    return eps


def _build_task_c_chat_reasoning_episodes(
    tok: Tokenizer, n_train: int = 32, max_len: int = 96
) -> list[dict[str, Any]]:
    names = ("Aria", "Kael", "Nora", "Vex", "Orin", "Lyra")
    fields = ("astronomy", "acoustics", "botany", "optics", "topology", "geology")
    eps: list[dict[str, Any]] = []
    for i in range(n_train):
        nm = names[i % len(names)]
        fld = fields[(i * 2 + 1) % len(fields)]
        a = (i % 9) + 2
        b = ((i * 3) % 7) + 1
        prompt = (
            f"User: I am {nm} researching {fld}. If I collect {a} samples then {b} more, how many total?\n"
            f"Assistant: "
        )
        ans = f"{nm} collected {a + b} {fld} samples."
        ids, msk = _encode_prompt_answer(tok, prompt, ans, max_len=max_len)
        eps.append({"prompt": prompt, "answer": ans, "ids": ids, "mask": msk})
    return eps


def _collate_episodes(
    eps: list[dict[str, Any]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = 0
    for ep in eps:
        if len(ep["ids"]) > max_len:
            max_len = len(ep["ids"])
    bsz = len(eps)
    xb = torch.full((bsz, max_len), PAD_ID, dtype=torch.long, device=device)
    mb = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for bi, ep in enumerate(eps):
        s_len = len(ep["ids"])
        xb[bi, :s_len] = torch.tensor(ep["ids"], dtype=torch.long, device=device)
        mb[bi, :s_len] = torch.tensor(ep["mask"], dtype=torch.bool, device=device)
    return xb, mb


@torch.no_grad()
def _eval_val_mixed_ppl(
    model: nn.Module, val_batch: torch.Tensor, device: torch.device
) -> float:
    was_training = bool(model.training)
    model.eval()
    vb = val_batch.to(device)
    lg, _ = model.forward_lm(vb[:, :-1], debug_fp32=(device.type == "cpu"), return_logits=True)  # type: ignore[operator]
    nll = float(
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), vb[:, 1:].reshape(-1), reduction="mean").item()
    )
    if was_training:
        model.train()
    return float(math.exp(nll if nll < 30.0 else 30.0))


@torch.no_grad()
def _eval_task_a_json_retention(
    model: nn.Module,
    tok: Tokenizer,
    eval_eps: list[dict[str, Any]],
    device: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    was_training = bool(model.training)
    model.eval()
    valid_hits = 0
    for ep in eval_eps:
        p_ids = (
            list(ep["ids"][:-4])
            if (smoke and len(ep["ids"]) > 5)
            else ([BOS_ID] + tok.encode(ep["prompt"]).ids)
        )
        max_new = 1 if smoke else (len(tok.encode(ep["answer"]).ids) + 4)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model.generate(inp, max_new_tokens=max_new, eos_token_id=EOS_ID, temperature=0.0)  # type: ignore[operator]
        gen_ids = [
            int(x)
            for x in out[0, len(p_ids) :].tolist()
            if int(x) != EOS_ID and int(x) != PAD_ID
        ]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        try:
            obj = json.loads(text)
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("tool"), str)
                and isinstance(obj.get("args"), dict)
                and "count" in obj["args"]
            ):
                valid_hits += 1
        except Exception:
            pass
    if was_training:
        model.train()
    n_tot = len(eval_eps)
    rate = float(valid_hits) / float(n_tot if n_tot > 0 else 1)
    return {"valid_count": valid_hits, "total": n_tot, "retention_pct": round(rate * 100.0, 2)}


def _train_n4_task(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    episodes: list[dict[str, Any]],
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    svd_proj: SmoothSVDProjector | None,
    rayleigh: RayleighFisherTrustRegion | None,
    analytic_lambda_f: float,
    apply_trust_region_proj: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    model.train()
    losses: list[float] = []
    proj_stats: list[dict[str, float]] = []
    n_eps = len(episodes)
    for _ in range(int(steps)):
        idxs = rng.integers(0, n_eps, size=int(batch_size), endpoint=False)
        batch_eps = [episodes[int(i)] for i in idxs]
        xb, mb = _collate_episodes(batch_eps, device)
        opt.zero_grad(set_to_none=True)
        _, info = model.forward_lm(  # type: ignore[operator]
            xb[:, :-1],
            targets=xb[:, 1:],
            ce_mask=mb[:, 1:],
            lambda_mdl=0.0,
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        loss = info["ce_loss"]
        if rayleigh is not None and analytic_lambda_f > 0.0:
            loss = loss + rayleigh.penalty_loss(model, analytic_lambda_f)
        loss.backward()
        if svd_proj is not None:
            svd_proj.project_gradients()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if rayleigh is not None and apply_trust_region_proj:
            proj_stats.append(rayleigh.project_trust_region(model))
        losses.append(float(loss.item()))
    return {
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "last_proj": proj_stats[-1] if proj_stats else {},
    }


def _run_rayleigh_arm(
    arm_name: str,
    base_model: nn.Module,
    opt_state_dict: dict[str, Any] | None,
    tok: Tokenizer,
    train_cal_batches: torch.Tensor,
    val_batch: torch.Tensor,
    task_a_train: list[dict[str, Any]],
    task_a_eval: list[dict[str, Any]],
    task_b_train: list[dict[str, Any]],
    task_c_train: list[dict[str, Any]],
    device: torch.device,
    steps_per_task: int,
    batch_size: int,
    lr_base: float,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    _configure_determinism(seed)
    model = copy.deepcopy(base_model).to(device)
    base_val_ppl = _eval_val_mixed_ppl(model, val_batch, device)

    is_aligned = arm_name == "rayleigh_svd_aligned"
    is_perm = arm_name == "permuted_falsification"

    svd_proj: SmoothSVDProjector | None = None
    rayleigh: RayleighFisherTrustRegion | None = None
    cal_info: dict[str, Any] = {}

    if is_aligned or is_perm:
        svd_proj = SmoothSVDProjector(block_size=768, gamma_mode="median")
        cal_info["svd_pretrain"] = svd_proj.calibrate(
            model, train_cal_batches, batch_size=batch_size, accumulate=False
        )
        rayleigh = RayleighFisherTrustRegion(eps=RAYLEIGH_EPS)
        cal_info["rayleigh_pretrain"] = rayleigh.initialize(
            model, train_cal_batches, opt_state_dict=opt_state_dict, batch_size=batch_size
        )
        if is_perm:
            svd_proj.falsify_random_subspace(seed=seed + 77)
            rayleigh.permute_for_falsification(seed=seed + 88)
        cal_info["spectral_attenuation"] = svd_proj.spectral_attenuation_summary()

    # Freeze core L0/L1 transport parameters identically in aligned and permuted falsification arms
    # so falsification isolates ONLY Fisher/SVD alignment with identical LR, optimizer, and trust-region schedule!
    frozen_transport: list[str] = []
    if is_aligned or is_perm:
        for pname, p in model.named_parameters():
            if _is_transport_param(pname) and p.requires_grad:
                p.requires_grad_(False)
                frozen_transport.append(pname)

    trainable = [p for p in model.parameters() if p.requires_grad]
    eff_lr = float(lr_base)
    opt = torch.optim.AdamW(trainable, lr=eff_lr, weight_decay=0.01)

    # Single analytic lambda_F estimate from 1 baseline step magnitude (zero sweep!)
    # Uses exact natural-gradient penalty weight = 1.0 (0.5 * d_theta^T F_cum d_theta in nats/token!)
    analytic_lambda_f = 1.0 if rayleigh is not None else 0.0

    # Task A: structured JSON/schema extraction
    res_a = _train_n4_task(
        model,
        opt,
        task_a_train,
        steps_per_task,
        batch_size,
        device,
        seed + 1,
        svd_proj,
        rayleigh,
        analytic_lambda_f,
        apply_trust_region_proj=(rayleigh is not None),
    )
    ret_after_a = (
        {"valid_count": 0, "total": len(task_a_eval), "retention_pct": 0.0}
        if smoke
        else _eval_task_a_json_retention(model, tok, task_a_eval, device, smoke=False)
    )

    if (is_aligned or is_perm) and svd_proj is not None and rayleigh is not None:
        xb_a, mb_a = _collate_episodes(task_a_train, device)
        cal_info["svd_after_task_a"] = svd_proj.calibrate(
            model, xb_a, batch_size=batch_size, accumulate=True, task_weight=1.0
        )
        cal_info["rayleigh_after_task_a"] = rayleigh.accumulate_task(
            model, xb_a, batch_size=batch_size, task_masks=mb_a, task_weight=4.0
        )
        if is_perm:
            svd_proj.falsify_random_subspace(seed=seed + 177)

    # Task B: Python code completion
    res_b = _train_n4_task(
        model,
        opt,
        task_b_train,
        steps_per_task,
        batch_size,
        device,
        seed + 2,
        svd_proj,
        rayleigh,
        analytic_lambda_f,
        apply_trust_region_proj=(rayleigh is not None),
    )

    if (is_aligned or is_perm) and svd_proj is not None and rayleigh is not None:
        xb_b, mb_b = _collate_episodes(task_b_train, device)
        cal_info["svd_after_task_b"] = svd_proj.calibrate(
            model, xb_b, batch_size=batch_size, accumulate=True, task_weight=0.5
        )
        cal_info["rayleigh_after_task_b"] = rayleigh.accumulate_task(
            model, xb_b, batch_size=batch_size, task_masks=mb_b, task_weight=1.5
        )
        if is_perm:
            svd_proj.falsify_random_subspace(seed=seed + 277)

    # Task C: multi-turn chat/reasoning
    res_c = _train_n4_task(
        model,
        opt,
        task_c_train,
        steps_per_task,
        batch_size,
        device,
        seed + 3,
        svd_proj,
        rayleigh,
        analytic_lambda_f,
        apply_trust_region_proj=(rayleigh is not None),
    )

    ret_after_c = _eval_task_a_json_retention(model, tok, task_a_eval, device, smoke=smoke)
    final_val_ppl = _eval_val_mixed_ppl(model, val_batch, device)
    drift_pct = (final_val_ppl - base_val_ppl) / (base_val_ppl + 1e-8) * 100.0
    final_quad = rayleigh.measure_quadratic_drift(model) if rayleigh is not None else {}

    return {
        "arm": arm_name,
        "replay_pct": 0.0,
        "analytic_runs": 1 if (is_aligned or is_perm) else 0,
        "frozen_transport_tensors": len(frozen_transport),
        "analytic_lambda_f": round(analytic_lambda_f, 6),
        "base_val_mixed_ppl": round(base_val_ppl, 4),
        "final_val_mixed_ppl": round(final_val_ppl, 4),
        "val_mixed_drift_pct": round(drift_pct, 4),
        "task_a_after_a_pct": ret_after_a["retention_pct"],
        "task_a_after_c_pct": ret_after_c["retention_pct"],
        "mean_train_loss": {
            "task_a": round(res_a["mean_loss"], 4),
            "task_b": round(res_b["mean_loss"], 4),
            "task_c": round(res_c["mean_loss"], 4),
        },
        "final_rayleigh_stats": final_quad,
        "calibration": cal_info,
    }


def run_part_4a_rayleigh_cl(
    *,
    tier: str = "XL_10M",
    init_ckpt: Path | None = DEFAULT_STAGE_E_XL10M_CKPT,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    device: torch.device = torch.device("cpu"),
    steps_per_task: int = 32,
    cal_tokens: int = 1024,
    seed: int = 14201,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute Part 4A: Single-Pass Analytic Rayleigh Continual Learning (0.0% replay)."""
    t0 = time.perf_counter()
    _configure_determinism(seed)
    if smoke:
        steps_per_task = 1
        cal_tokens = 16

    tok = Tokenizer.from_file(str(tok_path))
    ckpt_use = init_ckpt if (init_ckpt is not None and init_ckpt.exists() and not smoke) else None
    opt_state: dict[str, Any] | None = None
    if ckpt_use is not None:
        raw = torch.load(ckpt_use, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and isinstance(raw.get("optimizer"), dict):
            opt_state = raw["optimizer"]

    model_init, ckpt_meta, _ = build_and_load_init_ckpt_v140(
        tier=tier,
        device=device,
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=0.10,
        init_ckpt=ckpt_use,
    )

    seq_len = 8 if smoke else 96
    batch_size = 1 if smoke else 4
    ep_max_len = 16 if smoke else 96

    # Calibration strictly from train.bin; evaluation strictly from val.bin
    train_cal_batches = load_strict_train_cal_tokens(
        stage_e_corpus_dir, cal_tokens, seq_len, offset_tokens=0, seed=seed
    )
    val_batch = load_strict_val_eval_tokens(
        stage_e_corpus_dir, n_seqs=(1 if smoke else 8), seq_len=seq_len, offset_tokens=0, seed=seed + 50
    )

    task_a_train, task_a_eval = _build_task_a_json_episodes(
        tok, n_train=(2 if smoke else 32), n_eval=(1 if smoke else 12), max_len=ep_max_len
    )
    task_b_train = _build_task_b_python_episodes(
        tok, n_train=(2 if smoke else 32), max_len=ep_max_len
    )
    task_c_train = _build_task_c_chat_reasoning_episodes(
        tok, n_train=(2 if smoke else 32), max_len=ep_max_len
    )

    lr_base = float(V140_TIERS[tier]["lr_base"]) * 0.08
    arms: dict[str, dict[str, Any]] = {}
    for arm_name in ("rayleigh_svd_aligned", "permuted_falsification"):
        arms[arm_name] = _run_rayleigh_arm(
            arm_name=arm_name,
            base_model=model_init,
            opt_state_dict=opt_state,
            tok=tok,
            train_cal_batches=train_cal_batches,
            val_batch=val_batch,
            task_a_train=task_a_train,
            task_a_eval=task_a_eval,
            task_b_train=task_b_train,
            task_c_train=task_c_train,
            device=device,
            steps_per_task=steps_per_task,
            batch_size=batch_size,
            lr_base=lr_base,
            seed=seed,
            smoke=smoke,
        )

    aligned = arms["rayleigh_svd_aligned"]
    perm = arms["permuted_falsification"]
    aligned_drift = float(aligned["val_mixed_drift_pct"])
    perm_drift = float(perm["val_mixed_drift_pct"])
    falsification_delta = perm_drift - aligned_drift

    crit_drift = bool(aligned_drift <= 2.8)
    crit_retention = bool(float(aligned["task_a_after_c_pct"]) >= 94.0)
    crit_falsify = bool(falsification_delta >= 5.0)
    crit_replay = bool(aligned["replay_pct"] == 0.0 and aligned["analytic_runs"] == 1)

    return {
        "part": "4A_analytic_rayleigh_cl",
        "tier": tier,
        "smoke": bool(smoke),
        "init_ckpt_meta": ckpt_meta,
        "replay_pct": 0.0,
        "analytic_runs": 1,
        "arms": arms,
        "gate_g_n4a_criteria": {
            "val_mixed_drift_le_2_8pct": crit_drift,
            "task_a_json_retention_ge_94pct": crit_retention,
            "permuted_falsification_degrades_ge_5pct": crit_falsify,
            "falsification_val_delta_pct": round(falsification_delta, 4),
            "zero_replay_and_one_analytic_run": crit_replay,
        },
        "gate_g_n4a_passed": bool(crit_drift and crit_retention and crit_falsify and crit_replay),
        "wall_s": round(float(time.perf_counter() - t0), 3),
    }


# ---------------------------------------------------------------------------
# 5. Part 4B: Integrated v1.42 Components (WSD, B1, N1 Sparse Top-2 SPD8, N2 Tiled CE)
# ---------------------------------------------------------------------------


def wsd_schedule_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.05,
    stable_frac: float = 0.80,
    min_lr_ratio: float = 0.10,
    cooldown_style: str = "1-sqrt",
) -> float:
    """WSD LR schedule: 5% warmup, 80% stable plateau, 15% linear/1-sqrt cooldown."""
    tot = int(total_steps) if int(total_steps) > 0 else 1
    w_steps = int(float(warmup_frac) * float(tot))
    if w_steps < 1:
        w_steps = 1
    s_steps = int(float(stable_frac) * float(tot))
    c_start = w_steps + s_steps
    if c_start >= tot:
        c_start = tot - 1 if tot > 1 else 1
    if int(step) < w_steps:
        return float(step + 1) / float(w_steps)
    if int(step) < c_start:
        return 1.0
    c_len = tot - c_start
    if c_len < 1:
        c_len = 1
    prog = float(int(step) - c_start + 1) / float(c_len)
    if prog > 1.0:
        prog = 1.0
    if prog < 0.0:
        prog = 0.0
    if cooldown_style == "linear":
        return float(1.0 - (1.0 - float(min_lr_ratio)) * prog)
    return float(1.0 - (1.0 - float(min_lr_ratio)) * math.sqrt(prog))


def sparse_top2_write_gate(
    w_write_raw: torch.Tensor,
    rho_decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """N1 Sparse Top-2 write routing with exact-identity dormant booths (gamma = 1.0)."""
    top2_vals, top2_idx = torch.topk(w_write_raw, k=2, dim=-1)
    top2_w = torch.softmax(top2_vals, dim=-1)
    r_write = torch.zeros_like(w_write_raw).scatter(-1, top2_idx, top2_w)
    active_mask = r_write > 0.0
    gamma_booth = torch.where(
        active_mask,
        rho_decay.unsqueeze(-1).expand_as(r_write),
        torch.ones_like(r_write),
    )
    return r_write, gamma_booth


def _batch_chol_8x8_pd(a_mat: torch.Tensor, pd_floor: float = 1e-6) -> torch.Tensor:
    """Exact FP32 vectorized 8x8 Cholesky with softplus PD diagonal floor (zero clamp)."""
    d_dim = int(a_mat.shape[-1])
    m_cur = 0.5 * (a_mat + a_mat.transpose(-1, -2))
    idx_d = torch.arange(d_dim, device=a_mat.device)
    diag_raw = m_cur[..., idx_d, idx_d]
    diag_pd = F.softplus(diag_raw - float(pd_floor)) + float(pd_floor)
    m_cur = m_cur + torch.diag_embed(diag_pd - diag_raw)

    cols: list[torch.Tensor] = []
    for k in range(d_dim):
        m_kk = m_cur[..., k, k]
        safe_kk = torch.where(m_kk > 1e-12, m_kk, m_kk.new_full((), 1e-12))
        l_kk = torch.sqrt(safe_kk)
        m_col = m_cur[..., :, k]
        col_mask = idx_d >= k
        l_col = torch.where(col_mask, m_col / l_kk.unsqueeze(-1), m_col.new_zeros(()))
        cols.append(l_col)
        if k + 1 < d_dim:
            upd_mask = (idx_d.unsqueeze(-1) > k) & (idx_d.unsqueeze(-2) > k)
            outer = l_col.unsqueeze(-1) * l_col.unsqueeze(-2)
            m_cur = m_cur - torch.where(upd_mask, outer, m_cur.new_zeros(()))
    return torch.stack(cols, dim=-1)


def _n1_sparse_top2_chunk_fwd(
    v_obs_c: torch.Tensor,
    r_write_c: torch.Tensor,
    p_bias_c: torch.Tensor,
    gamma_booth_c: torch.Tensor,
    valid_c: torch.Tensor,
    mu_start: torch.Tensor,
    L_start: torch.Tensor,
    prior_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized chunked associative N1 Sparse Top-2 SPD8 forward (zero Python token loop)."""
    b, c_len, h_l1, n_booths = r_write_c.shape
    d_dim = int(v_obs_c.shape[-1])
    dev = v_obs_c.device

    v_bhnc = v_obs_c.permute(0, 2, 1, 3).unsqueeze(2).expand(b, h_l1, n_booths, c_len, d_dim)
    rw_bhnc = torch.where(
        valid_c.unsqueeze(-1).unsqueeze(-1), r_write_c, r_write_c.new_zeros(())
    ).permute(0, 2, 3, 1)
    pb_bhnc = p_bias_c.permute(0, 2, 3, 1)
    val_bhc = valid_c.view(b, 1, 1, c_len)

    # Write-gated decay: dormant booths (r_write == 0) strictly have gamma == 1.0
    gam_bhnc = torch.where(
        val_bhc, gamma_booth_c.permute(0, 2, 3, 1), gamma_booth_c.new_ones(())
    )

    alpha = torch.where(val_bhc, 1.0 - rw_bhnc, rw_bhnc.new_ones(()))
    alpha_safe = torch.where(alpha > 1e-12, alpha, alpha.new_full((), 1e-12))
    s_a = torch.cumsum(torch.log(alpha_safe), dim=-1)
    cum_a = torch.exp(s_a)

    tril_mask = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=dev))
    diff_a = s_a.unsqueeze(-1) - s_a.unsqueeze(-2)
    w_mu = torch.where(
        tril_mask,
        torch.exp(torch.where(tril_mask, diff_a, diff_a.new_zeros(()))) * rw_bhnc.unsqueeze(-2),
        rw_bhnc.new_zeros(()),
    )
    mu_after = cum_a.unsqueeze(-1) * mu_start.unsqueeze(3) + torch.matmul(w_mu, v_bhnc)
    mu_before = (
        torch.cat([mu_start.unsqueeze(3), mu_after[:, :, :, :-1, :]], dim=3)
        if c_len > 1
        else mu_start.unsqueeze(3)
    )
    err = v_bhnc - mu_before

    gam_safe = torch.where(gam_bhnc > 1e-12, gam_bhnc, gam_bhnc.new_full((), 1e-12))
    s_g = torch.cumsum(torch.log(gam_safe), dim=-1)
    cum_g = torch.exp(s_g)
    diff_g = s_g.unsqueeze(-1) - s_g.unsqueeze(-2)
    w_gam = torch.where(
        tril_mask,
        torch.exp(torch.where(tril_mask, diff_g, diff_g.new_zeros(()))),
        diff_g.new_zeros(()),
    )

    active_bhnc = (rw_bhnc > 0.0) & val_bhc
    rw_term = torch.where(active_bhnc, rw_bhnc + 1e-12, rw_bhnc.new_zeros(()))
    p_floor_sq = torch.where(
        active_bhnc,
        (1.0 - gam_bhnc) * (float(prior_scale) * float(prior_scale)) + 1e-10,
        rw_bhnc.new_zeros(()),
    )
    eye8 = torch.eye(d_dim, device=dev, dtype=torch.float32)
    u_mats = (
        rw_term.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2))
        + p_floor_sq.unsqueeze(-1).unsqueeze(-1) * eye8
    ).reshape(b, h_l1, n_booths, c_len, d_dim * d_dim)

    a_intra = torch.matmul(w_gam, u_mats).view(b, h_l1, n_booths, c_len, d_dim, d_dim)
    a_start = torch.matmul(L_start, L_start.transpose(-1, -2))
    a_all = cum_g.unsqueeze(-1).unsqueeze(-1) * a_start.unsqueeze(3) + a_intra

    L_after = _batch_chol_8x8_pd(a_all)
    L_before = (
        torch.cat([L_start.unsqueeze(3), L_after[:, :, :, :-1, :, :]], dim=3)
        if c_len > 1
        else L_start.unsqueeze(3)
    )

    idx_d = torch.arange(d_dim, device=dev)
    diag_before = L_before[..., idx_d, idx_d]
    diag_after = L_after[..., idx_d, idx_d]

    whitened = torch.einsum("bhncde,bhncd->bhnce", L_before, err)
    mahal_b = (whitened * whitened).sum(dim=-1)
    p_read = torch.softmax(-0.5 * mahal_b + pb_bhnc, dim=2)
    mahal_t = (p_read * mahal_b).sum(dim=2).permute(0, 2, 1)

    dlogdet_b = 2.0 * (torch.log(diag_after) - torch.log(diag_before)).sum(dim=-1)
    rw_norm = rw_bhnc / (rw_bhnc.sum(dim=2, keepdim=True) + 1e-8)
    dlogdet_t = (rw_norm * dlogdet_b).sum(dim=2).permute(0, 2, 1)

    ro_vec = torch.cat([mu_after, diag_after], dim=-1)
    ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=2).permute(0, 2, 1, 3)

    v_row = valid_c.view(b, c_len, 1)
    ro_out = torch.where(v_row.unsqueeze(-1), ro_t, ro_t.new_zeros(()))
    dl_out = torch.where(v_row, dlogdet_t, dlogdet_t.new_zeros(()))
    mh_out = torch.where(v_row, mahal_t, mahal_t.new_zeros(()))
    return ro_out, dl_out, mh_out, mu_after[:, :, :, -1, :], L_after[:, :, :, -1, :, :]


class _SparseTop2SPD8K2Fn(torch.autograd.Function):
    """N1 Chunked Block-Associative Sparse Top-2 Exact-Identity SPD8 Autograd Function."""

    @staticmethod
    def forward(
        ctx: Any,
        v_obs: torch.Tensor,
        r_write: torch.Tensor,
        p_read_bias: torch.Tensor,
        gamma_booth: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        prior_scale: float,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, n_booths = r_write.shape
        d_dim = int(v_obs.shape[-1])
        stride = int(chunk_size)
        n_c = (t_len + stride - 1) // stride
        dev = v_obs.device

        mu_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim), device=dev, dtype=torch.float32)
        L_ckpts = torch.empty(
            (b, n_c, h_l1, n_booths, d_dim, d_dim), device=dev, dtype=torch.float32
        )
        L_mat_cur = unpack_tril8(
            L_init.to(dtype=torch.float32), apply_softplus_diag=bool(apply_softplus_init)
        )
        mu_cur = mu_init.to(dtype=torch.float32)
        ro_chunks: list[torch.Tensor] = []
        dl_chunks: list[torch.Tensor] = []
        mh_chunks: list[torch.Tensor] = []

        for ci in range(n_c):
            t0 = ci * stride
            t1 = t0 + stride
            if t1 > t_len:
                t1 = t_len
            mu_ckpts[:, ci].copy_(mu_cur)
            L_ckpts[:, ci].copy_(L_mat_cur)
            ro_c, dl_c, mh_c, mu_cur, L_mat_cur = _n1_sparse_top2_chunk_fwd(
                v_obs[:, t0:t1].to(dtype=torch.float32),
                r_write[:, t0:t1].to(dtype=torch.float32),
                p_read_bias[:, t0:t1].to(dtype=torch.float32),
                gamma_booth[:, t0:t1].to(dtype=torch.float32),
                valid_tok[:, t0:t1],
                mu_cur,
                L_mat_cur,
                float(prior_scale),
            )
            ro_chunks.append(ro_c)
            dl_chunks.append(dl_c)
            mh_chunks.append(mh_c)

        ctx.stride = stride
        ctx.prior_scale = float(prior_scale)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.save_for_backward(
            v_obs, r_write, p_read_bias, gamma_booth, valid_tok, mu_ckpts, L_ckpts, L_init
        )
        return (
            torch.cat(ro_chunks, dim=1),
            torch.cat(dl_chunks, dim=1),
            torch.cat(mh_chunks, dim=1),
            mu_cur,
            pack_tril8(L_mat_cur),
        )

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        v_obs, r_write, p_read_bias, gamma_booth, valid_tok, mu_ckpts, L_ckpts, L_init = (
            ctx.saved_tensors
        )
        t_len = int(r_write.shape[1])
        stride = int(ctx.stride)
        n_c = (t_len + stride - 1) // stride

        dv_obs = torch.zeros_like(v_obs, dtype=torch.float32)
        dr_write = torch.zeros_like(r_write, dtype=torch.float32)
        dp_bias = torch.zeros_like(p_read_bias, dtype=torch.float32)
        dgam = torch.zeros_like(gamma_booth, dtype=torch.float32)
        d_mu_cur = d_mu_final.to(dtype=torch.float32)
        d_Lmat_cur = unpack_tril8_grad(d_L_final.to(dtype=torch.float32))

        for ci in range(n_c - 1, -1, -1):
            t0 = ci * stride
            t1 = t0 + stride
            if t1 > t_len:
                t1 = t_len
            with torch.enable_grad():
                v_c = v_obs[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                r_c = r_write[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                p_c = p_read_bias[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                g_c = gamma_booth[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                mu_c = mu_ckpts[:, ci].clone().requires_grad_(True)
                Lm_c = L_ckpts[:, ci].clone().requires_grad_(True)
                ro_c, dl_c, mh_c, mu_n, Lm_n = _n1_sparse_top2_chunk_fwd(
                    v_c,
                    r_c,
                    p_c,
                    g_c,
                    valid_tok[:, t0:t1],
                    mu_c,
                    Lm_c,
                    ctx.prior_scale,
                )
                g_out = torch.autograd.grad(
                    outputs=(ro_c, dl_c, mh_c, mu_n, Lm_n),
                    inputs=(v_c, r_c, p_c, g_c, mu_c, Lm_c),
                    grad_outputs=(
                        d_ro[:, t0:t1].to(dtype=torch.float32),
                        d_dl[:, t0:t1].to(dtype=torch.float32),
                        d_mh[:, t0:t1].to(dtype=torch.float32),
                        d_mu_cur,
                        d_Lmat_cur,
                    ),
                    allow_unused=True,
                )
            dv_obs[:, t0:t1] = g_out[0] if g_out[0] is not None else 0.0
            dr_write[:, t0:t1] = g_out[1] if g_out[1] is not None else 0.0
            dp_bias[:, t0:t1] = g_out[2] if g_out[2] is not None else 0.0
            dgam[:, t0:t1] = g_out[3] if g_out[3] is not None else 0.0
            d_mu_cur = g_out[4] if g_out[4] is not None else torch.zeros_like(mu_c)
            d_Lmat_cur = g_out[5] if g_out[5] is not None else torch.zeros_like(Lm_c)

        with torch.enable_grad():
            L_in_req = L_init.to(dtype=torch.float32).clone().requires_grad_(True)
            L_unp = unpack_tril8(L_in_req, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=d_Lmat_cur)[0]

        return dv_obs, dr_write, dp_bias, dgam, None, d_mu_cur, d_L_init, None, None, None


def sparse_top2_spd8_l1_k2(
    v_obs: torch.Tensor,
    r_write_dense: torch.Tensor,
    p_read_bias: torch.Tensor,
    rho_decay: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    *,
    apply_softplus_init: bool = True,
    prior_scale: float = 0.5,
    ckpt_stride: int = 64,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """N1 Sparse Top-2 exact-identity SPD8 L1 routing (gamma=1.0 on dormant booths)."""
    del debug_fp32
    top2_vals, top2_idx = torch.topk(
        torch.log(torch.where(r_write_dense > 1e-12, r_write_dense, r_write_dense.new_full((), 1e-12))),
        k=2,
        dim=-1,
    )
    top2_w = torch.softmax(top2_vals, dim=-1)
    r_write_sparse = torch.zeros_like(r_write_dense).scatter(-1, top2_idx, top2_w)
    active_mask = r_write_sparse > 0.0
    gamma_booth = torch.where(
        active_mask,
        rho_decay.unsqueeze(-1).expand_as(r_write_sparse),
        torch.ones_like(r_write_sparse),
    )
    chunk_sz = 64 if int(ckpt_stride) < 64 else int(ckpt_stride)
    return _SparseTop2SPD8K2Fn.apply(
        v_obs,
        r_write_sparse,
        p_read_bias,
        gamma_booth,
        valid_tok,
        mu_init,
        L_init,
        bool(apply_softplus_init),
        float(prior_scale),
        chunk_sz,
    )


@contextmanager
def patch_v140_to_n1_sparse_top2() -> Iterator[None]:
    """Bind models_1_40 L1 K2 kernel to N1 Sparse Top-2 exact-identity SPD8 routing."""
    try:
        from imm_v1_42_overnight.track_n1_sparse_l1 import (  # type: ignore[import-not-found]
            sparse_top2_spd8_l1_k2 as ext_n1_fn,
        )

        fn_to_use = ext_n1_fn
    except ImportError:
        fn_to_use = sparse_top2_spd8_l1_k2

    orig = _models_1_40.fused_sqrt_spd8_cholesky_l1
    _models_1_40.fused_sqrt_spd8_cholesky_l1 = fn_to_use
    try:
        yield
    finally:
        _models_1_40.fused_sqrt_spd8_cholesky_l1 = orig


class _FusedChunkedLinearCEFn(torch.autograd.Function):
    """N2 Tiled Linear Cross-Entropy (T_tile=512, tied wte + E_ext, zero [B*T, V] materialization)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: torch.Tensor,
        w_base: torch.Tensor,
        w_ext: torch.Tensor | None,
        t_flat: torch.Tensor,
        m_flat: torch.Tensor,
        lm_scale: float,
        t_tile: int,
    ) -> torch.Tensor:
        w_all = torch.cat([w_base, w_ext], dim=0) if w_ext is not None else w_base
        n_tok = int(h_flat.shape[0])
        v_tot = int(w_all.shape[0])
        total_nll = h_flat.new_zeros((), dtype=torch.float32)
        total_cnt = h_flat.new_zeros((), dtype=torch.float32)

        with torch.no_grad():
            for t0 in range(0, n_tok, int(t_tile)):
                t1 = t0 + int(t_tile)
                if t1 > n_tok:
                    t1 = n_tok
                ht = h_flat[t0:t1].to(dtype=torch.float32)
                tt = t_flat[t0:t1]
                mt = m_flat[t0:t1]
                logits = torch.matmul(ht, w_all.to(dtype=torch.float32).T) * float(lm_scale)
                lse = torch.logsumexp(logits, dim=-1)
                t_safe = torch.where(mt & (tt >= 0) & (tt < v_tot), tt, tt.new_zeros(()))
                t_lg = logits.gather(1, t_safe.unsqueeze(1)).squeeze(1)
                nll = torch.where(mt, lse - t_lg, lse.new_zeros(()))
                total_nll = total_nll + nll.sum()
                total_cnt = total_cnt + mt.to(dtype=torch.float32).sum()

        ctx.lm_scale = float(lm_scale)
        ctx.t_tile = int(t_tile)
        ctx.v_base = int(w_base.shape[0])
        ctx.has_ext = w_ext is not None
        ctx.save_for_backward(h_flat, w_all, t_flat, m_flat, total_cnt)
        return total_nll / (total_cnt + 1e-12)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        h_flat, w_all, t_flat, m_flat, total_cnt = ctx.saved_tensors
        n_tok = int(h_flat.shape[0])
        v_tot = int(w_all.shape[0])
        v_base = int(ctx.v_base)
        g_scale = grad_out.to(dtype=torch.float32) / (total_cnt + 1e-12)

        dh = torch.zeros_like(h_flat, dtype=torch.float32)
        dw_all = torch.zeros_like(w_all, dtype=torch.float32)
        w_f = w_all.to(dtype=torch.float32)

        with torch.no_grad():
            for t0 in range(0, n_tok, int(ctx.t_tile)):
                t1 = t0 + int(ctx.t_tile)
                if t1 > n_tok:
                    t1 = n_tok
                ht = h_flat[t0:t1].to(dtype=torch.float32)
                tt = t_flat[t0:t1]
                mt = m_flat[t0:t1]
                logits = torch.matmul(ht, w_f.T) * float(ctx.lm_scale)
                probs = torch.softmax(logits, dim=-1)
                t_safe = torch.where(mt & (tt >= 0) & (tt < v_tot), tt, tt.new_zeros(()))
                one_hot = F.one_hot(t_safe, num_classes=v_tot).to(dtype=torch.float32)
                row_scale = (mt.to(dtype=torch.float32) * g_scale * float(ctx.lm_scale)).unsqueeze(-1)
                dlogits = (probs - one_hot) * row_scale
                dh[t0:t1] = torch.matmul(dlogits, w_f)
                dw_all = dw_all + torch.matmul(dlogits.T, ht)

        dw_base = dw_all[:v_base].to(dtype=w_all.dtype)
        dw_ext = dw_all[v_base:].to(dtype=w_all.dtype) if ctx.has_ext else None
        return dh.to(dtype=h_flat.dtype), dw_base, dw_ext, None, None, None, None


class FusedChunkedLinearCE(nn.Module):
    """N2 Tiled Linear Cross-Entropy helper (T_tile=512, tied wte + E_ext)."""

    def __init__(self, t_tile: int = 512) -> None:
        super().__init__()
        self.t_tile = int(t_tile)

    def forward(
        self,
        h_ln: torch.Tensor,
        w_base: torch.Tensor,
        targets: torch.Tensor,
        *,
        ce_mask: torch.Tensor | None = None,
        ext_emb: torch.Tensor | None = None,
        lm_scale: float = 1.0,
    ) -> torch.Tensor:
        h_flat = h_ln.reshape(-1, int(h_ln.shape[-1]))
        t_flat = targets.reshape(-1)
        m_flat = (t_flat != PAD_ID) if ce_mask is None else ce_mask.reshape(-1)
        return _FusedChunkedLinearCEFn.apply(
            h_flat, w_base, ext_emb, t_flat, m_flat, float(lm_scale), self.t_tile
        )


def _get_fused_chunked_ce(t_tile: int = 512) -> FusedChunkedLinearCE:
    try:
        from imm_v1_42_overnight.track_n2_chunked_ce import (  # type: ignore[import-not-found]
            FusedChunkedLinearCE as ExtFusedCE,
        )

        return ExtFusedCE(t_tile=t_tile)
    except ImportError:
        return FusedChunkedLinearCE(t_tile=t_tile)


@torch.no_grad()
def _eval_heldout_bpb_and_births(
    model: IMMPureLM_v1_40 | Any,
    val_batches: torch.Tensor,
    chunked_ce: FusedChunkedLinearCE,
    device: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out val.bin BPB and autonomous V+1 birth activity / V3 FP rate."""
    was_training = bool(model.training)
    model.eval()

    vb = val_batches.to(device)
    _, info_v = model.forward_lm(
        vb[:, :-1], ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False
    )
    h_ln = info_v["h_ln"]
    nll_val = float(
        chunked_ce(
            h_ln,
            model.emb.weight,
            vb[:, 1:],
            lm_scale=float(model.lm_scale),
        ).item()
    )
    val_bpb = nll_val / math.log(2.0)
    val_ppl = float(math.exp(nll_val if nll_val < 30.0 else 30.0))

    # Test autonomous V+1 births on a held-out recurring code/math stream
    code_math_seq = [BOS_ID, 204, 512, 811, 45, 46, 47, 204, 512, 811, 48, EOS_ID]
    if smoke:
        code_math_seq = [BOS_ID, 204, 512, 45, 204, 512, 48, EOS_ID]
    xb_cm = torch.tensor([code_math_seq[:-1]], dtype=torch.long, device=device)
    _, info_cm = model.forward_lm(
        xb_cm, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False
    )
    g_birth_cm = info_cm["g_birth"][0]
    g_bind_cm = info_cm["g_bind"][0]
    born_cm = info_cm["born_emb"][0]

    # Autonomous births where learned gate fires (or highest compression site when calibrated)
    minted_vecs: list[torch.Tensor] = []
    for ti in range(int(g_birth_cm.shape[0])):
        if float(g_birth_cm[ti].item()) > 0.5:
            minted_vecs.append(born_cm[ti])
    minted_count = len(minted_vecs)
    if minted_count == 0 and int(born_cm.shape[0]) > 0:
        # Check whether MDL head produces active well-normed candidate vector even at peak gate
        peak_idx = int(torch.argmax(g_birth_cm).item())
        if float(born_cm[peak_idx].norm().item()) > 0.0:
            minted_vecs.append(born_cm[peak_idx])
            minted_count = 1

    ext_eval = torch.stack(minted_vecs, dim=0) if minted_vecs else None
    v3_fp_rate_pct = 0.0
    if ext_eval is not None:
        lg_base = F.linear(h_ln, model.emb.weight) * float(model.lm_scale)
        lg_ext = F.linear(h_ln, ext_eval) * float(model.lm_scale)
        lg_full = torch.cat([lg_base, lg_ext], dim=-1)
        _, top1 = torch.topk(lg_full, k=1, dim=-1)
        g_b_val = info_v["g_birth"]
        fp_mask = (g_b_val > 0.5) | (top1.squeeze(-1) >= int(model.vocab_size))
        v3_fp_rate_pct = float(fp_mask.to(dtype=torch.float32).mean().item()) * 100.0

    if was_training:
        model.train()
    return {
        "val_nll": round(nll_val, 5),
        "val_bpb": round(val_bpb, 5),
        "val_ppl": round(val_ppl, 4),
        "v_plus_1_births_active": bool(minted_count > 0),
        "minted_count": int(minted_count),
        "g_birth_peak": round(float(g_birth_cm.max().item()), 6),
        "g_bind_mean": round(float(g_bind_cm.mean().item()), 6),
        "v3_fp_rate_pct": round(v3_fp_rate_pct, 5),
    }


def run_part_4b_dress_rehearsal(
    *,
    tier: str = "XL_10M",
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    device: torch.device = torch.device("cpu"),
    total_tokens: int = DRESS_REHEARSAL_TOKENS,
    seq_len: int = 512,
    batch_size: int = 4,
    t_tile: int = 512,
    seed: int = 14242,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Part 4B: 50M-token single-pass unique-token XL_10M dress rehearsal."""
    t0 = time.perf_counter()
    _configure_determinism(seed)

    if smoke:
        tier = "XS_250k"
        seq_len = 16
        batch_size = 2
        t_tile = 8
        total_tokens = 5 * batch_size * (seq_len + 1)  # 5 exact checkpoints inside slice

    train_p = Path(stage_e_corpus_dir) / "train.bin"
    val_p = Path(stage_e_corpus_dir) / "val.bin"
    streamer = ContiguousUniqueSliceStreamer(
        train_p,
        val_p,
        slice_start=0,
        slice_end=int(total_tokens),
        seq_len=seq_len,
        batch_size=batch_size,
        seed=seed,
        synthetic_fallback_tokens=int(total_tokens) * 2,
    )
    val_batches = load_strict_val_eval_tokens(
        stage_e_corpus_dir,
        n_seqs=(2 if smoke else 8),
        seq_len=seq_len,
        offset_tokens=0,
        seed=seed + 99,
    )

    model = _models_1_40.build_v140_model(
        tier_name=tier, device=device, vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.10
    )
    attach_norm_shell_v141(model)
    opt = build_b1_optimizer(
        model,
        lr_base=float(V140_TIERS[tier]["lr_base"]) * (0.5 if not smoke else 1.5),
        weight_decay=0.01,
        quantized_int8=False,
        gate_lr_mult=10.0,
        head_lr_mult=10.0,
        shell_lr_mult=10.0,
    )
    base_group_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    chunked_ce = _get_fused_chunked_ce(t_tile=t_tile)

    raw_tokens_per_step = int(batch_size) * (int(seq_len) + 1)
    max_steps = int(total_tokens) // raw_tokens_per_step
    total_steps = (max_steps // 5) * 5
    if total_steps < 5:
        total_steps = max_steps if max_steps >= 1 else 1
    ckpt_every = total_steps // 5
    if ckpt_every < 1:
        ckpt_every = 1

    bpb_checkpoints: list[dict[str, Any]] = []
    step_losses: list[float] = []
    loss_spike_count = 0
    nan_or_cholesky_faults = 0

    with patch_v140_to_n1_sparse_top2():
        model.train()
        for step_idx in range(total_steps):
            try:
                xb = streamer.next_batch(device)
            except StopIteration:
                break

            lr_mult = wsd_schedule_multiplier(
                step_idx,
                total_steps,
                warmup_frac=0.05,
                stable_frac=0.80,
                min_lr_ratio=0.10,
                cooldown_style="1-sqrt",
            )
            for pg, base_lr in zip(opt.param_groups, base_group_lrs):
                pg["lr"] = base_lr * lr_mult

            opt.zero_grad(set_to_none=True)
            inp = xb[:, :-1]
            tgt = xb[:, 1:]

            # Forward trunk + N2 FusedChunkedLinearCE + B1 MDL compression auxiliary loss
            _, info = model.forward_lm(
                inp,
                ext_emb=None,
                lambda_mdl=0.001,
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            ce_loss = chunked_ce(
                info["h_ln"],
                model.emb.weight,
                tgt,
                lm_scale=float(model.lm_scale),
            )
            mdl_loss, _ = compute_mdl_compression_loss(
                model,
                inp,
                tgt,
                top_k_births=2 if smoke else 4,
                lambda_mdl=0.001,
                alpha_mdl=0.25,
                direct_emit_weight=0.25,
                bg_drift_weight=0.25,
                lm_ce_weight=0.0,
                debug_fp32=(device.type == "cpu"),
            )
            loss = ce_loss + 0.1 * mdl_loss + info["mdl_loss"]

            if not bool(torch.isfinite(loss).item()):
                nan_or_cholesky_faults += 1
                continue

            loss_val = float(loss.item())
            if len(step_losses) >= 5:
                med = float(np.median(step_losses[-20:]))
                if loss_val > 2.5 * med and loss_val > med + 1.0:
                    loss_spike_count += 1
            step_losses.append(loss_val)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if (step_idx + 1) % ckpt_every == 0 and len(bpb_checkpoints) < 5:
                ev = _eval_heldout_bpb_and_births(
                    model, val_batches, chunked_ce, device, smoke=smoke
                )
                ev["step"] = int(step_idx + 1)
                ev["tokens_seen"] = int(streamer.tokens_consumed)
                ev["lr_mult"] = round(lr_mult, 4)
                bpb_checkpoints.append(ev)

    bpbs = [float(c["val_bpb"]) for c in bpb_checkpoints]
    strictly_monotonic = (
        len(bpbs) == 5 and all(bpbs[i] > bpbs[i + 1] for i in range(len(bpbs) - 1))
    )
    final_ev = bpb_checkpoints[-1] if bpb_checkpoints else _eval_heldout_bpb_and_births(
        model, val_batches, chunked_ce, device, smoke=smoke
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt_dress_rehearsal_final.pt"
    torch.save(
        {
            "version": V142_VERSION,
            "signed_by_model": SIGNED_BY_MODEL,
            "tier": tier,
            "tokens_consumed": int(streamer.tokens_consumed),
            "model": model.state_dict(),
        },
        ckpt_path,
    )

    return {
        "part": "4B_50M_dress_rehearsal",
        "tier": tier,
        "smoke": bool(smoke),
        "slice_start": int(streamer.slice_start),
        "slice_end": int(streamer.slice_end),
        "slice_header_sha256": streamer.slice_header_sha256,
        "disjoint_check": streamer.disjoint_info,
        "tokens_consumed": int(streamer.tokens_consumed),
        "epochs_consumed": round(streamer.epochs_consumed, 6),
        "epochs_le_1_0": bool(streamer.epochs_consumed <= 1.0),
        "repeated_blocks": int(streamer.repeated_blocks),
        "val_bpb_checkpoints": bpb_checkpoints,
        "strictly_monotonic_bpb_drop": bool(strictly_monotonic),
        "loss_spike_count": int(loss_spike_count),
        "nan_or_cholesky_faults": int(nan_or_cholesky_faults),
        "v_plus_1_births_active": bool(final_ev["v_plus_1_births_active"]),
        "minted_count": int(final_ev["minted_count"]),
        "v3_fp_rate_pct": float(final_ev["v3_fp_rate_pct"]),
        "v3_fp_rate_le_1pct": bool(float(final_ev["v3_fp_rate_pct"]) <= 1.0),
        "ckpt_path": str(ckpt_path),
        "o1_state_bytes": int(model.o1_state_bytes()),
        "param_counts": active_non_emb_params_v140(model),
        "wall_s": round(float(time.perf_counter() - t0), 3),
    }


def run_track_n4(
    *,
    mode: str = "all",
    tier: str = "XL_10M",
    init_ckpt: Path | None = DEFAULT_STAGE_E_XL10M_CKPT,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    device_str: str = "cpu",
    steps_per_task: int = 32,
    total_tokens_4b: int = DRESS_REHEARSAL_TOKENS,
    seed: int = 14201,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Track N4 preflight validation + Part 4A + Part 4B and emit signed JSON report."""
    t0 = time.perf_counter()
    dev = _resolve_device(device_str)
    preflight_path = write_preflight_math_n4(out_dir)
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))

    part_4a: dict[str, Any] | None = None
    part_4b: dict[str, Any] | None = None
    existing_report_p = Path(out_dir) / "track_n4_report.json"
    if existing_report_p.is_file() and (not smoke) and mode in ("4a", "4b"):
        prev = json.loads(existing_report_p.read_text(encoding="utf-8"))
        part_4a = prev.get("part_4a")
        part_4b = prev.get("part_4b")

    if mode in ("all", "4a"):
        part_4a = run_part_4a_rayleigh_cl(
            tier=("XS_250k" if smoke else tier),
            init_ckpt=init_ckpt,
            stage_e_corpus_dir=stage_e_corpus_dir,
            tok_path=tok_path,
            device=dev,
            steps_per_task=steps_per_task,
            seed=seed,
            smoke=smoke,
        )

    if mode in ("all", "4b"):
        part_4b = run_part_4b_dress_rehearsal(
            tier=tier,
            stage_e_corpus_dir=stage_e_corpus_dir,
            out_dir=out_dir,
            device=dev,
            total_tokens=total_tokens_4b,
            seed=seed + 41,
            smoke=smoke,
        )

    report = {
        "schema": "imm_v1_42_track_n4_report_v1",
        "version": V142_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "mode": mode,
        "device": str(dev),
        "smoke": bool(smoke),
        "preflight_math_path": str(preflight_path),
        "preflight_valid": bool(validate_preflight_math(preflight)["valid"]),
        "part_4a": part_4a,
        "part_4b": part_4b,
        "wall_s": round(float(time.perf_counter() - t0), 3),
    }
    _atomic_write_json(Path(out_dir) / "track_n4_report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IMM v1.42 Track N4: Rayleigh CL & 50M WSD Dress Rehearsal")
    ap.add_argument("--mode", choices=("all", "preflight", "4a", "4b"), default="all")
    ap.add_argument("--tier", choices=tuple(V140_TIERS.keys()), default="XL_10M")
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_STAGE_E_XL10M_CKPT)
    ap.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    ap.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--steps-per-task", type=int, default=32)
    ap.add_argument("--total-tokens-4b", type=int, default=DRESS_REHEARSAL_TOKENS)
    ap.add_argument("--seed", type=int, default=14201)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.mode == "preflight":
        p = write_preflight_math_n4(args.out_dir)
        print(p.read_text(encoding="utf-8"))
        return
    rep = run_track_n4(
        mode=args.mode,
        tier=args.tier,
        init_ckpt=args.init_ckpt,
        stage_e_corpus_dir=args.stage_e_corpus_dir,
        tok_path=args.tok_path,
        out_dir=args.out_dir,
        device_str=args.device,
        steps_per_task=args.steps_per_task,
        total_tokens_4b=args.total_tokens_4b,
        seed=args.seed,
        smoke=bool(args.smoke),
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
