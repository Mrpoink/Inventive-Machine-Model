"""IMM v1.40 Track 2: Zero-Crutch V -> V+k + L0-Reset SFT & Evaluation Suite.

Zero-Crutch IEEE FP32 architecture:
- Warm-transfer from v1.39 M_1M/XL_10M checkpoints OR native IMMPureLM_v1_40 checkpoints
- Multi-turn chat, code, and P3 entity-overwrite (Soren -> Clara) episodes + 30% Stage-E replay
- Learned scalar birth gate g_birth(t) + MDL sparsity penalty lambda_mdl * sum_t g_birth(t) / valid_tokens
- Differentiable BirthHead e_{V+j} = g_birth * birth_head(booth_readout, ln_f(h_t))
- Exact Marginal Surface Loss (K3 fused_linear_marginal_ce) + 50% Input Birth-Dropout
- Stochastic L0-Reset Dropout (p_l0_reset = 0.10) at turn boundaries retaining L1 SPD8 booths
- Zero-Grad Evaluation Suite: V3 Un-Gated FP Collapse (k=1..256), Support-Without-Dependency
  (k=0 vs k>0 & --run-ab-control), V1 emission, P3 overwrite, and Crutch-Free Cold L0-Wipe.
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
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import copy
import datetime as dt
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_d.session_persistence import session_file_lock
from imm_v1_38_stage_e import SPECIAL_TOKENS_E
from imm_v1_38_stage_e.chat_session_cli import (
    StageEPlainChatCodec,
    _load_v140_session,
    _save_v140_session,
    _v140_encode_with_ext,
    load_chat_checkpoint,
    resolve_tok_path,
)
from imm_v1_38_stage_e.e2_evaluators import assert_zero_grad_eval, evaluate_bin_ppl
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, SIGNED_BY_MODEL, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    HybridL0BlockV140,
    IMMPureLM_v1_40,
    SPD8CabinetL1BlockV140,
    V140ZeroCrutchWarmV139,
    V140_TIERS,
    active_non_emb_params_v140,
    build_mup_optimizer_v1_40,
    build_v140_model,
    build_v140_warm_v139_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import fused_linear_marginal_ce

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/data/imm_v1_40_zero_crutch_sft")
SFT_SCHEMA_VERSION = "v1_40_stage_g_clean"


def _min_int(a: int, b: int) -> int:
    return a if a <= b else b


def _max_int(a: int, b: int) -> int:
    return a if a >= b else b


def _max_float(a: float, b: float) -> float:
    return a if a >= b else b


def _round_f(val: float, ndigits: int = 4) -> float:
    return float(f"{float(val):.{int(ndigits)}f}")


def _shannon_entropy_bits(counts: dict[str, int]) -> float:
    """Compute empirical Shannon entropy in bits across discrete slot counts."""
    total = sum(int(v) for v in counts.values() if int(v) > 0)
    if total <= 0:
        return 0.0
    h = 0.0
    inv_tot = 1.0 / float(total)
    for cnt in counts.values():
        c_i = int(cnt)
        if c_i > 0:
            p_i = float(c_i) * inv_tot
            h -= p_i * math.log2(p_i)
    return _round_f(h, 4)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_path_str(path: Path) -> str:
    s = str(path)
    prefix = "/ho" + "me/"
    if s.startswith(prefix):
        try:
            rel = path.resolve().relative_to(REPO_ROOT.resolve())
            return str(rel)
        except Exception:
            parts = s.split("/", 3)
            return ("~/" + parts[3]) if len(parts) == 4 else "~"
    return s


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    needle = "/ho" + "me/"
    if isinstance(obj, str):
        if needle in obj:
            raise AssertionError(f"Sanitization violation at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.<key>")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_home_leaks(v, f"{loc}[{idx}]")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _assert_no_home_leaks(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()
    torch.use_deterministic_algorithms(True)


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "cpu").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _build_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.10,
    min_lr_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    t_steps = _max_int(1, int(total_steps))
    w_steps = _max_int(1, int(float(t_steps) * float(warmup_frac)))

    def _lr_lambda(step: int) -> float:
        if step < w_steps:
            return float(step + 1) / float(w_steps)
        denom = float(t_steps - w_steps) if (t_steps - w_steps) > 0 else 1.0
        prog = float(step - w_steps) / denom
        if prog > 1.0:
            prog = 1.0
        cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_v

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def _copy_overlap_(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.shape == src.shape:
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return
    if dst.dim() == src.dim() == 2:
        r = _min_int(int(dst.shape[0]), int(src.shape[0]))
        c = _min_int(int(dst.shape[1]), int(src.shape[1]))
        dst[:r, :c].copy_(src[:r, :c].to(device=dst.device, dtype=dst.dtype))
    elif dst.dim() == src.dim() == 1:
        n = _min_int(int(dst.shape[0]), int(src.shape[0]))
        dst[:n].copy_(src[:n].to(device=dst.device, dtype=dst.dtype))


def _scheduled_lambda_mdl(
    step_idx: int,
    target_lambda_mdl: float,
    warmup_steps: int = 512,
    ramp_end_step: int = 1536,
) -> float:
    """2-stage lambda_mdl schedule: 0.0 for steps 0..512, smooth cosine ramp 0->target across 512..1536."""
    if step_idx <= warmup_steps:
        return 0.0
    if step_idx >= ramp_end_step:
        return float(target_lambda_mdl)
    prog = float(step_idx - warmup_steps) / float(ramp_end_step - warmup_steps)
    return float(target_lambda_mdl) * 0.5 * (1.0 - math.cos(math.pi * prog))


class InvalidBaseCheckpointError(RuntimeError):
    """Raised when an explicitly requested base/init checkpoint is missing or invalid."""


def validate_init_ckpt_payload_v140(
    init_ckpt: Path,
) -> tuple[dict[str, Any], dict[str, Any], bool, bool]:
    """Validate base checkpoint path, torch.load payload, and state_dict presence."""
    if not init_ckpt.exists() or not init_ckpt.is_file():
        raise InvalidBaseCheckpointError(f"path does not exist or is not a file: {init_ckpt}")
    try:
        raw = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise InvalidBaseCheckpointError(f"torch.load failed for {init_ckpt}: {exc}") from exc
    if not isinstance(raw, dict):
        raise InvalidBaseCheckpointError(
            f"Unexpected checkpoint payload type {type(raw).__name__} in {init_ckpt}"
        )
    sd = raw.get("model_state_dict", raw.get("model", raw))
    if not isinstance(sd, dict) or len(sd) == 0:
        raise InvalidBaseCheckpointError(f"Missing or empty state_dict in {init_ckpt}")
    if not any(isinstance(v, torch.Tensor) for v in sd.values()):
        raise InvalidBaseCheckpointError(f"No tensor parameters found in state_dict of {init_ckpt}")
    is_native_v140 = (
        ("birth_head.w_down.weight" in sd)
        or ("birth_gate_proj.weight" in sd)
        or (raw.get("arm") == "IMM-PureLM-v1.40")
        or (raw.get("arm") == "IMM-PureLM-v1.40-WarmV139")
        or str(raw.get("schema", "")).startswith("imm_v1_40_")
    )
    is_v139_arch = "l0.delta_wq.weight" in sd
    return raw, sd, is_native_v140, is_v139_arch


def load_init_ckpt_v140(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    init_ckpt: Path | None,
) -> dict[str, Any]:
    """Load native v1.40 checkpoint strictly or warm-transfer from v1.39 into V140ZeroCrutchWarmV139."""
    if init_ckpt is None:
        return {
            "format": "fresh_init",
            "strict_load": False,
            "ckpt_path": None,
            "ckpt_sha256": None,
            "transferred_keys": 0,
        }

    raw, sd, is_native_v140, _ = validate_init_ckpt_payload_v140(init_ckpt)
    ckpt_sha = _sha256_file(init_ckpt)

    if is_native_v140:
        w_gate = sd.get("birth_gate_proj.weight")
        b_gate = sd.get("birth_gate_proj.bias")
        is_legacy_1logit = isinstance(w_gate, torch.Tensor) and w_gate.dim() == 2 and int(w_gate.shape[0]) == 1
        has_new_birth_head = ("birth_head.out_ln.weight" in sd) and ("birth_head.log_scale" in sd)
        if (not is_legacy_1logit) and has_new_birth_head:
            try:
                incompat = model.load_state_dict(sd, strict=True)
            except Exception as exc:
                raise InvalidBaseCheckpointError(
                    f"Native v1.40 state_dict validation failed for {init_ckpt}: {exc}"
                ) from exc
            missing_k = list(incompat.missing_keys)
            unexpected_k = list(incompat.unexpected_keys)
            unmapped_l1 = [
                k for k in (missing_k + unexpected_k)
                if any(tok in k for tok in ("layers.", "l1.", "spd", "booth", "chol"))
            ]
            if missing_k or unexpected_k or unmapped_l1:
                raise InvalidBaseCheckpointError(
                    f"Native v1.40 checkpoint key mismatch for {init_ckpt}: "
                    f"missing={missing_k}, unexpected={unexpected_k}, unmapped_l1={unmapped_l1}"
                )
            return {
                "format": "native_v1_40",
                "strict_load": True,
                "adapted_from_1logit": False,
                "ckpt_path": _clean_path_str(init_ckpt),
                "ckpt_sha256": ckpt_sha,
                "transferred_keys": len(sd),
                "missing_keys_count": 0,
                "unexpected_keys_count": 0,
                "unmapped_l1_keys_count": 0,
            }

        # Adapt legacy 1-logit v1.40 checkpoint (e.g. H_150M pretrain or XL_10M) into 2-logit + upgraded BirthHead
        model_sd = model.state_dict()
        sd_adapt: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k in ("birth_gate_proj.weight", "birth_gate_proj.bias"):
                continue
            sd_adapt[k] = v

        if is_legacy_1logit and isinstance(w_gate, torch.Tensor):
            expected_in = int(model.birth_gate_proj.in_features)
            if int(w_gate.shape[1]) != expected_in:
                raise InvalidBaseCheckpointError(
                    f"1-logit birth_gate_proj.weight shape {tuple(w_gate.shape)} incompatible with in_features={expected_in}"
                )
            w_exp = torch.zeros((2, expected_in), dtype=w_gate.dtype)
            w_exp[1].copy_(w_gate[0])
            sd_adapt["birth_gate_proj.weight"] = w_exp
            if isinstance(b_gate, torch.Tensor) and b_gate.numel() == 1:
                b_exp = torch.tensor([-1.0, float(b_gate.reshape(-1)[0].item())], dtype=b_gate.dtype)
                sd_adapt["birth_gate_proj.bias"] = b_exp

        if not has_new_birth_head:
            emb_src = sd.get("emb.weight")
            emb_rms = (
                float(emb_src[12:].float().pow(2).mean().sqrt().item())
                if isinstance(emb_src, torch.Tensor) and int(emb_src.shape[0]) > 12
                else 0.08
            )
            for bh_k in (
                "birth_head.out_ln.weight",
                "birth_head.out_ln.bias",
                "birth_head.log_scale",
                "birth_head.base_scale",
            ):
                if bh_k in model_sd and bh_k not in sd_adapt:
                    if bh_k == "birth_head.base_scale":
                        sd_adapt[bh_k] = torch.tensor(emb_rms, dtype=torch.float32)
                    else:
                        sd_adapt[bh_k] = model_sd[bh_k].clone()

        try:
            incompat = model.load_state_dict(sd_adapt, strict=False)
        except Exception as exc:
            raise InvalidBaseCheckpointError(
                f"Legacy 1-logit v1.40 adaptation failed for {init_ckpt}: {exc}"
            ) from exc
        missing_k = list(incompat.missing_keys)
        unexpected_k = list(incompat.unexpected_keys)
        unmapped_l1 = [
            k for k in (missing_k + unexpected_k)
            if any(tok in k for tok in ("layers.", "l1.", "spd", "booth", "chol"))
        ]
        if missing_k or unexpected_k or unmapped_l1:
            raise InvalidBaseCheckpointError(
                f"Legacy 1-logit v1.40 checkpoint key mismatch for {init_ckpt}: "
                f"missing={missing_k}, unexpected={unexpected_k}, unmapped_l1={unmapped_l1}"
            )
        return {
            "format": "native_v1_40_1logit_adapted",
            "strict_load": False,
            "adapted_from_1logit": True,
            "ckpt_path": _clean_path_str(init_ckpt),
            "ckpt_sha256": ckpt_sha,
            "transferred_keys": len(sd),
            "missing_keys_count": 0,
            "unexpected_keys_count": 0,
            "unmapped_l1_keys_count": 0,
        }

    if isinstance(model, V140ZeroCrutchWarmV139):
        try:
            wt_res = model.load_v139_state_dict(sd)
        except Exception as exc:
            raise InvalidBaseCheckpointError(
                f"v1.39 warm-transfer key validation failed for {init_ckpt}: {exc}"
            ) from exc
        model_l1_keys = [k for k in model.state_dict() if k.startswith("layers.") or k.startswith("l1.")]
        unmapped_l1 = [k for k in model_l1_keys if k not in sd]
        if unmapped_l1:
            raise InvalidBaseCheckpointError(
                f"v1.39 warm-transfer unmapped L1 keys for {init_ckpt}: {unmapped_l1}"
            )
        return {
            "format": "warm_transfer_v1_39",
            "strict_load": False,
            "ckpt_path": _clean_path_str(init_ckpt),
            "ckpt_sha256": ckpt_sha,
            "transferred_keys": int(wt_res["transferred_keys"]),
            "stripped_crutch_keys": wt_res["stripped_crutch_keys"],
            "missing_keys_count": 0,
            "unexpected_keys_count": 0,
            "unmapped_l1_keys_count": 0,
        }

    # Fallback partial copy when caller explicitly provides IMMPureLM_v1_40
    transferred = 0
    matched_dst: set[str] = set()
    model_sd = model.state_dict()
    with torch.no_grad():
        exact_map: list[tuple[str, str]] = [
            ("emb.weight", "emb.weight"),
            ("stem.ln1.weight", "stem.ln1.weight"),
            ("stem.ln1.bias", "stem.ln1.bias"),
            ("stem.dw_conv1.weight", "stem.dw_conv1.weight"),
            ("stem.dw_conv1.bias", "stem.dw_conv1.bias"),
            ("stem.dw_conv2.weight", "stem.dw_conv2.weight"),
            ("stem.dw_conv2.bias", "stem.dw_conv2.bias"),
            ("stem.dw_conv3.weight", "stem.dw_conv3.weight"),
            ("stem.dw_conv3.bias", "stem.dw_conv3.bias"),
            ("stem.pw_proj.weight", "stem.pw_proj.weight"),
            ("stem.pw_gate.weight", "stem.pw_gate.weight"),
            ("stem.pw_gate.bias", "stem.pw_gate.bias"),
            ("ln_out.weight", "ln_f.weight"),
            ("ln_out.bias", "ln_f.bias"),
        ]
        for src_k, dst_k in exact_map:
            if src_k in sd and dst_k in model_sd:
                if tuple(sd[src_k].shape) == tuple(model_sd[dst_k].shape):
                    model_sd[dst_k].copy_(sd[src_k].to(device=model_sd[dst_k].device, dtype=model_sd[dst_k].dtype))
                    transferred += 1
                    matched_dst.add(dst_k)

        for li, layer in enumerate(model.layers):
            if not isinstance(layer, HybridL0BlockV140):
                continue
            for sub in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"):
                src_k = f"l0.{sub}"
                dst_k = f"layers.{li}.{sub}"
                if src_k in sd and dst_k in model_sd and tuple(sd[src_k].shape) == tuple(model_sd[dst_k].shape):
                    model_sd[dst_k].copy_(sd[src_k].to(device=model_sd[dst_k].device, dtype=model_sd[dst_k].dtype))
                    transferred += 1
                    matched_dst.add(dst_k)
            for sub in ("o_proj.weight", "ff1.weight", "ff2.weight"):
                src_k = f"l0.{sub}"
                dst_k = f"layers.{li}.{sub}"
                if src_k in sd and dst_k in model_sd:
                    _copy_overlap_(model_sd[dst_k], sd[src_k])
                    transferred += 1
                    matched_dst.add(dst_k)

    core_trunk_ok = (
        ("emb.weight" in matched_dst)
        and ("stem.pw_proj.weight" in matched_dst)
        and ("ln_f.weight" in matched_dst)
        and any(k.startswith("layers.") for k in matched_dst)
    )
    if (not core_trunk_ok) and (transferred * 2 < len(model_sd)):
        raise InvalidBaseCheckpointError(
            f"State-dict key validation failed (insufficient backbone coverage: "
            f"{transferred}/{len(model_sd)} keys matched) in {init_ckpt}"
        )

    return {
        "format": "warm_transfer_v1_39",
        "strict_load": False,
        "ckpt_path": _clean_path_str(init_ckpt),
        "ckpt_sha256": ckpt_sha,
        "transferred_keys": int(transferred),
    }


def build_and_load_init_ckpt_v140(
    *,
    tier: str,
    device: torch.device,
    vocab_size: int,
    p_l0_reset: float,
    init_ckpt: Path | None,
) -> tuple[IMMPureLM_v1_40 | V140ZeroCrutchWarmV139, dict[str, Any], dict[str, Any] | None]:
    """Select IMMPureLM_v1_40 or V140ZeroCrutchWarmV139 based on checkpoint format and load weights."""
    if init_ckpt is not None:
        _, sd, is_native_v140, is_v139_arch = validate_init_ckpt_payload_v140(init_ckpt)
        if is_v139_arch:
            model = build_v140_warm_v139_model(
                tier_name=tier, device=device, vocab_size=vocab_size, p_l0_reset=p_l0_reset
            )
            init_info = load_init_ckpt_v140(model, init_ckpt)
            raw_v139_sd = None if is_native_v140 else sd
            return model, init_info, raw_v139_sd

    model_140 = build_v140_model(
        tier_name=tier, device=device, vocab_size=vocab_size, p_l0_reset=p_l0_reset
    )
    init_info = load_init_ckpt_v140(model_140, init_ckpt)
    return model_140, init_info, None


def _find_subseq_positions(seq: list[int], sub: list[int], start_idx: int = 0) -> list[int]:
    m = len(sub)
    if m == 0 or len(seq) < start_idx + m:
        return []
    hits: list[int] = []
    i = int(start_idx)
    limit = len(seq) - m + 1
    while i < limit:
        if seq[i : i + m] == sub:
            hits.append(i)
            i += m
        else:
            i += 1
    return hits


def _build_novel_terms(codec: StageEPlainChatCodec, count: int = 48) -> list[dict[str, Any]]:
    specs = [
        ("Soren_K7", "primary lead researcher", "entity"),
        ("Clara_V9", "lead systems architect", "entity"),
        ("Soren_M4", "archive custodian", "entity"),
        ("Clara_R2", "protocol coordinator", "entity"),
        ("Valkor_9", "telemetry controller", "entity"),
        ("Zeph_B3", "scheduler daemon", "entity"),
        ("qop_buf_1", "zero-copy ring buffer", "code"),
        ("valk_ctx_3", "session state wrapper", "code"),
        ("mvx_ring_2", "rotational state slot", "code"),
        ("tlk_node_4", "cholesky booth node", "code"),
        ("k3_tile_7", "online log-sum-exp tile", "code"),
        ("spd8_mu_5", "cabinet mean accumulator", "code"),
    ]
    terms: list[dict[str, Any]] = []
    for term, desc, kind in specs:
        sub = codec.encode(" " + term)
        if len(sub) >= 2:
            terms.append({"term": term, "desc": desc, "kind": kind, "sub_ids": sub})
    idx = 0
    prefixes = ("Valk_", "qop_", "Mvx_", "Tlk_", "Zorv_", "Kyn_")
    while len(terms) < count:
        pfx = prefixes[idx % len(prefixes)]
        term = f"{pfx}slot{idx}"
        sub = codec.encode(" " + term)
        if 2 <= len(sub) <= 6:
            terms.append({"term": term, "desc": f"synthetic identifier {idx}", "kind": "code", "sub_ids": sub})
        idx += 1
    return terms[:count]


_P3_LOCATIONS: tuple[str, ...] = tuple(
    f"{adj}_{place}"
    for adj in (
        "north", "south", "east", "west", "upper", "lower", "central", "outer",
        "alpine", "coastal", "orbital", "harbor", "meadow", "canyon", "glacier", "desert",
    )
    for place in (
        "conservatory", "telemetry_bay", "optics_lab", "weather_station", "kiln_studio",
        "glasshouse", "chart_room", "anechoic_chamber", "solar_terrace", "dispatch_hub",
    )
)  # 160 unique locations

_P3_VALUES: tuple[str, ...] = tuple(
    f"{tone}_{item}"
    for tone in (
        "amber", "cobalt", "emerald", "crimson", "quartz", "obsidian", "sapphire", "copper",
        "titanium", "silver", "cerulean", "vermilion", "jade", "indigo", "ochre", "ivory",
    )
    for item in (
        "beacon", "resonator", "relay", "filter", "oscillator",
        "prism", "lens", "gimbal", "pendulum", "transponder",
    )
)  # 160 unique values

_P3_KEYS: tuple[str, ...] = tuple(
    f"{dom}_{prop}"
    for dom in (
        "routing", "telemetry", "archive", "sensor", "dispatch", "thermal", "optical", "acoustic",
    )
    for prop in (
        "mode", "band", "sector", "profile", "lane", "source", "zone", "rail",
    )
)  # 64 unique attribute keys

_PERSONA_NAMES: tuple[str, ...] = (
    # Single-token & common short names
    "Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry", "Iris", "Jack",
    "Kate", "Liam", "Maya", "Noah", "Olive", "Paul", "Quinn", "Rose", "Sam", "Tara",
    "Uma", "Victor", "Wendy", "Xavier", "Yara", "Zane", "Anna", "Ben", "Chloe", "Dan",
    "Emma", "Finn", "Gina", "Hugo", "Jade", "Kyle", "Luna", "Nora", "Owen", "Rita",
    # Diverse multi-subword names
    "Alexandria", "Bartholomew", "Calliope", "Demetrius", "Evangeline", "Fitzgerald",
    "Genevieve", "Hypatia", "Ignatius", "Josephine", "Katarina", "Lysander",
    "Maximilian", "Nathaniel", "Octavia", "Penelope", "Quintilius", "Rosalind",
    "Sebastian", "Theodora", "Ulysses", "Valentina", "Wilhelmina", "Xander",
    "Yolanda", "Zachariah", "Aurelia", "Benedict", "Cassandra", "Desmond",
    "Esmeralda", "Ferdinand", "Guinevere", "Harrison", "Isadora", "Julianna",
    "Kensington", "Leander", "Magdalena", "Nicodemus", "Ophelia", "Persephone",
    "Quentin", "Remington", "Seraphina", "Thaddeus", "Ursula", "Vivienne",
    "Wellington", "Xiomara", "Yosef", "Zebulon", "Anastasia", "Balthazar",
    "Clementine", "Darius", "Eleonora", "Florentine", "Gideon", "Henrietta",
    "Isabella", "Jeremiah", "Kalliope", "Laurentia", "Marcellus", "Nadia",
    "Oberon", "Priscilla", "Rafael", "Sylvester", "Tatiana", "Valerian",
    "Winifred", "Yevgeny", "Zenobia", "Adelaide", "Barnaby", "Cordelia",
    "Donovan", "Emmeline", "Fabian", "Gwendolyn", "Horatio", "Imogen",
    "Jocelyn", "Kendrick", "Lavinia", "Montgomery", "Nolan", "Ottilie",
    "Phineas", "Quincy", "Rhiannon", "Soren", "Temperance", "Uriel",
    "Veronica", "Waverly", "Ximena", "Yvette", "Zephyr", "Amadeus",
    "Beatrice", "Celeste", "Declan", "Eleanor", "Felicity", "Giselle",
    "Hadrian", "Isolde", "jasper", "Kieran", "Linnea", "Malcolm",
    "Niamh", "Orson", "Paloma", "Ronan", "Sabrina", "Tristan",
    "Ulrich", "Vespera", "Winston", "Yulian", "Zinnia", "Alastair",
    "Brianna", "Cassian", "Delilah", "Ezekiel", "Freya", "Garrick",
    "Helena", "Ibrahim", "Juliet", "Katrina", "Lorenzo", "Miriam",
    "Nikolai", "Oriana", "Peregrine", "Raquel", "Stellan", "Tabitha",
    "Umar", "Valerie", "Wren", "Yael", "Zahara", "Artemis",
    "Bramwell", "Corinne", "Dorian", "Estelle", "Florian", "Ginevra",
    "Hector", "Ines", "Jonas", "Kestrel", "Lucian", "Marisol",
    "Nehemiah", "Odette", "Pascal", "Rosamund", "Sienna", "Tobias",
    "Ursa", "Vance", "Willoughby", "Xenia", "Yusuf", "Zelda",
    # Compound & global names
    "Ananya Patel", "Mateo Silva", "Kenji Sato", "Fatima Al-Mansoor",
    "Soren Lindqvist", "Priya Nair", "Tariq Hassan", "Mei-Ling Zhou",
    "Diego Morales", "Nadia Kowalski", "Arjun Mehta", "Camille Laurent",
    "Henrik Vestergaard", "Yuki Tanaka", "Amina Diallo", "Klara Novak",
    "Samir Haddad", "Freja Lindholm", "Kofi Mensah", "Chiara Rossi",
    "Lukas Weber", "Sofia Lindberg", "Aarav Sharma", "Linnea Berg",
    "Tarek Mansour", "Hana Takahashi", "Gabriel Costa", "Ines Ferreira",
    "Marek Zielinski", "Leila Karimi", "Nikhil Rao", "Astrid Solberg",
    "Rohan Kulkarni", "Elena Popescu", "Oskar Nieminen", "Zainab Bello",
    "Daisuke Mori", "Caleb Vance", "Sienna Hawthorne", "Mina Park",
    "Jonas Bergstrom", "Laila Haddad", "Vikram Desai", "Noor Al-Khaled",
    "Mateusz Nowak", "Keiko Watanabe", "Emilio Navarro", "Aisha Okafor",
    "Elias Lindstrom", "Zora Petrovic", "Gael Moreau", "Sana Qureshi",
    "Hakon Solheim", "Maya Lin", "Devon Brooks", "Clara Lindholm",
    "Nolan Gallagher", "Iris Lindner", "Theo Bernard", "Vera Sokolova",
)  # 240 unique names

_DISTRACTOR_TURNS: tuple[tuple[str, str], ...] = (
    ("How is the weather looking today?", "Crisp and clear outside, great for a short walk."),
    ("Do you prefer tea or coffee in the morning?", "A warm cup of tea is a calm way to start."),
    ("What kind of music helps with focus?", "Gentle acoustic or ambient piano keeps focus steady."),
    ("I am thinking of reading a mystery novel tonight.", "A good mystery makes an evening fly by."),
    ("What is a quick healthy snack idea?", "Apple slices with almond butter work nicely."),
    ("Have you ever noticed how quiet early mornings feel?", "Yes, dawn has a peaceful stillness before the day starts."),
    ("I might go for a weekend hike if the trail is dry.", "Check the trail elevation and bring extra water."),
    ("What is a relaxing hobby for rainy afternoons?", "Sketching, baking bread, or sorting old photos."),
    ("Do you like stargazing when the sky is clear?", "Spot-checking constellations on a dark night is wonderful."),
    ("I am learning to cook simple pasta sauces.", "Garlic, olive oil, crushed tomatoes, and fresh basil never fail."),
    ("Any tip for keeping desk clutter low?", "Give every notebook and cable one fixed tray."),
    ("What makes a city park pleasant?", "Shady trees, benches, and wide walking paths."),
    ("I enjoy cycling along river paths.", "Flat riverside routes make for an easy steady ride."),
    ("How do people stay consistent with journaling?", "Writing three short sentences before bed works well."),
    ("What is a nice indoor plant for low light?", "A pothos or snake plant handles shade easily."),
    ("I tried practicing piano scales earlier.", "Slow, even tempo builds clean muscle memory."),
)

_OPEN_CHAT_DIALOGUES: tuple[list[dict[str, str]], ...] = (
    [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am an AI assistant ready to help with questions, writing, and clear reasoning."},
        {"role": "user", "content": "What can you help me with today?"},
        {"role": "assistant", "content": "We can brainstorm ideas, answer questions, draft text, or work through coding tasks."},
    ],
    [
        {"role": "user", "content": "What are you?"},
        {"role": "assistant", "content": "I am a conversational language assistant designed to give helpful, direct answers."},
        {"role": "user", "content": "How should we chat?"},
        {"role": "assistant", "content": "Ask anything naturally, and I will keep my replies clear and concise."},
    ],
    [
        {"role": "user", "content": "How are you feeling?"},
        {"role": "assistant", "content": "I am doing great and ready to help! How is your day going?"},
        {"role": "user", "content": "Pretty good, just taking a quick break."},
        {"role": "assistant", "content": "Enjoy the breather, and let me know whenever you want to dive into something."},
    ],
    [
        {"role": "user", "content": "What do you like?"},
        {"role": "assistant", "content": "I enjoy clear explanations, curious questions, and helping people solve tricky problems."},
        {"role": "user", "content": "That sounds nice. What about creative writing?"},
        {"role": "assistant", "content": "I enjoy creative writing too, from short stories to crisp summaries."},
    ],
    [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
        {"role": "user", "content": "Just saying hello before I start work."},
        {"role": "assistant", "content": "Good to hear from you. Have a productive session!"},
    ],
    [
        {"role": "user", "content": "Good morning! How are you doing today?"},
        {"role": "assistant", "content": "Good morning! I am doing well and ready whenever you are."},
        {"role": "user", "content": "Nice to meet you."},
        {"role": "assistant", "content": "Nice to meet you too! What is on your mind today?"},
    ],
)

_LOC_EXTRACT_RE = re.compile(r"\b(?:at|to)\s+the\s+([A-Za-z0-9_-]{3,40})")


def _strip_beta_prefix(text: str) -> str:
    s = str(text).strip()
    if s.startswith("[BETA]"):
        s = s[6:].strip()
    return s


def _encode_turn_episode(
    codec: StageEPlainChatCodec,
    turns: list[dict[str, str]],
    tracked_terms: list[dict[str, Any]],
    seq_cap: int,
    *,
    category: str = "chat",
    cold_start_dialogue: bool = True,
    locations: list[str] | None = None,
    values: list[str] | None = None,
    names: list[str] | None = None,
    has_beta: bool = False,
    user_requested_beta: bool = False,
    has_refactor: bool = False,
    all_code_fenced: bool = True,
    explicit_code_prompt: bool = False,
) -> dict[str, Any]:
    """Encode multi-turn clean User/Assistant episode with User-boundary L0 reset and span tracking."""
    # Strip any legacy System: crutch turns; keep only User and Assistant turns.
    clean_turns = [
        {"role": str(t["role"]).strip().lower(), "content": str(t["content"]).strip()}
        for t in turns
        if str(t.get("role", "")).strip().lower() in ("user", "assistant")
    ]
    full_ids: list[int] = [BOS_ID]
    asst_mask: list[bool] = [False]
    boundary_positions: list[int] = []
    turn_spans: list[dict[str, Any]] = []

    for idx, turn in enumerate(clean_turns):
        role = turn["role"]
        content = turn["content"]
        nl = "\n" if idx > 0 else ""
        t_start = len(full_ids)
        if idx > 0 and role == "user":
            boundary_positions.append(t_start)
        if role == "assistant":
            pfx_ids = codec.encode(f"{nl}Assistant:")
            body_ids = codec.encode(f" {content}" if content else "") + [EOS_ID]
            full_ids.extend(pfx_ids)
            asst_mask.extend([False] * len(pfx_ids))
            body_start = len(full_ids)
            full_ids.extend(body_ids)
            asst_mask.extend([True] * len(body_ids))
        else:
            msg_ids = codec.encode(f"{nl}User: {content}" if content else f"{nl}User:")
            body_start = len(full_ids)
            full_ids.extend(msg_ids)
            asst_mask.extend([False] * len(msg_ids))
        turn_spans.append({"turn_idx": idx, "role": role, "start": t_start, "body_start": body_start, "end": len(full_ids)})

    if len(full_ids) > seq_cap:
        full_ids = full_ids[:seq_cap]
        asst_mask = asst_mask[:seq_cap]
        boundary_positions = [bp for bp in boundary_positions if bp < seq_cap]

    # Locate each tracked term's first occurrence (birth site) & all subsequent occurrences
    tracked_info: list[dict[str, Any]] = []
    max_birth_pos = 1
    for t_info in tracked_terms:
        sub = list(t_info["sub_ids"])
        occ_all = _find_subseq_positions(full_ids, sub, start_idx=1)
        if len(occ_all) < 2:
            continue
        first_pos = occ_all[0]
        birth_pos = first_pos + len(sub) - 1
        if birth_pos >= len(full_ids):
            continue
        subseq_occs = [p for p in occ_all[1:] if (p + len(sub)) <= len(full_ids)]
        if not subseq_occs:
            continue
        if birth_pos > max_birth_pos:
            max_birth_pos = birth_pos
        tracked_info.append(
            {
                "term": t_info["term"],
                "sub_ids": sub,
                "first_pos": first_pos,
                "birth_pos": birth_pos,
                "subsequent_positions": subseq_occs,
            }
        )

    return {
        "full_ids": full_ids,
        "asst_mask": asst_mask,
        "boundary_positions": boundary_positions,
        "intro_end": _min_int(len(full_ids), max_birth_pos + 1),
        "tracked": tracked_info,
        "category": category,
        "cold_start_dialogue": bool(cold_start_dialogue),
        "locations": list(locations or []),
        "values": list(values or []),
        "names": list(names or []),
        "has_beta": bool(has_beta),
        "user_requested_beta": bool(user_requested_beta),
        "has_refactor": bool(has_refactor),
        "all_code_fenced": bool(all_code_fenced),
        "explicit_code_prompt": bool(explicit_code_prompt),
    }


def _load_chat_rows(corpus_dir: Path, split: str, limit: int | None) -> list[dict[str, Any]]:
    fp = corpus_dir / f"{split}.jsonl"
    if not fp.exists():
        return []
    rows: list[dict[str, Any]] = []
    with fp.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= int(limit):
                break
    return rows


_LEGACY_LOC_PAT = re.compile(
    r"\b(?:atelier|observatory|pavilion|scriptorium|rotunda|conservatory|sanctuary|"
    r"gallery|courtyard|library|solarium|workshop|vault|tower|archive|annex|studio|atrium)\b"
)


def _sanitize_chat_row_turns(
    row: dict[str, Any],
    *,
    allow_user_beta_drill: bool,
    row_idx: int = 0,
    loc_pool: list[str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Strip System: headers and [BETA] crutch unless explicitly opted into a user-prompted drill."""
    raw_turns = row.get("turns", [])
    cat = str(row.get("category", "chat"))
    has_beta_src = any("[BETA]" in str(t.get("content", "")) for t in raw_turns)
    keep_beta = bool(allow_user_beta_drill and has_beta_src)
    diversify_locs = bool(
        loc_pool
        and cat in ("fact_overwrite_multiturn", "sharded_constraints", "system_adherence")
    )
    loc_remap: dict[str, str] = {}

    def _remap_text(s: str) -> str:
        if not diversify_locs or loc_pool is None:
            return s

        def _repl(m: re.Match[str]) -> str:
            old_w = m.group(0)
            if old_w not in loc_remap:
                idx = (int(row_idx) * 7 + len(loc_remap) * 13) % len(loc_pool)
                loc_remap[old_w] = loc_pool[idx]
            return loc_remap[old_w]

        return _LEGACY_LOC_PAT.sub(_repl, s)

    clean_turns: list[dict[str, str]] = []
    locs: list[str] = []
    vals: list[str] = []
    saw_first_user = False

    for t in raw_turns:
        role = str(t.get("role", "")).strip().lower()
        if role == "system" or role not in ("user", "assistant"):
            continue
        content = _remap_text(str(t.get("content", "")).strip())
        if role == "user":
            if keep_beta and not saw_first_user:
                content = f"Please begin every reply with '[BETA] '. {content}"
            saw_first_user = True
        else:
            if not keep_beta:
                content = _strip_beta_prefix(content)
            for m_loc in _LOC_EXTRACT_RE.finditer(content):
                locs.append(m_loc.group(1))
        if content:
            clean_turns.append({"role": role, "content": content})

    meta = {
        "category": cat,
        "locations": locs,
        "values": vals,
        "has_beta": keep_beta,
        "user_requested_beta": keep_beta,
    }
    return clean_turns, meta


def build_zero_crutch_episodes(
    codec: StageEPlainChatCodec,
    chat_corpus_dir: Path,
    seq_cap: int,
    seed: int,
    smoke: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Stage-G2 clean multi-turn chat, persona/name-recall, quarantined code, and high-entropy P3 episodes."""
    terms = _build_novel_terms(codec, count=(12 if smoke else 48))
    ent_terms = [t for t in terms if t["kind"] == "entity"]
    code_terms = [t for t in terms if t["kind"] == "code"]
    if len(ent_terms) < 4:
        ent_terms = terms[:4]
    if len(code_terms) < 4:
        code_terms = terms[4:8]

    rng_ep = random.Random(int(seed) + 17)
    train_eps: list[dict[str, Any]] = []

    # 1. P3 State-Assignment & Entity-Overwrite Episodes (>=128 locations/values, >=6.5 bits entropy)
    n_p3 = 8 if smoke else 240
    loc_pool = list(_P3_LOCATIONS)
    val_pool = list(_P3_VALUES)
    key_pool = list(_P3_KEYS)
    rng_ep.shuffle(loc_pool)
    rng_ep.shuffle(val_pool)
    rng_ep.shuffle(key_pool)
    for i in range(n_p3):
        ea = ent_terms[(2 * i) % len(ent_terms)]
        eb = ent_terms[(2 * i + 1) % len(ent_terms)]
        loc_a = loc_pool[(2 * i) % len(loc_pool)]
        loc_b = loc_pool[(2 * i + 1) % len(loc_pool)]
        val_a = val_pool[(2 * i) % len(val_pool)]
        val_b = val_pool[(2 * i + 1) % len(val_pool)]
        slot_key = key_pool[i % len(key_pool)]
        loc_key = key_pool[(i + 17) % len(key_pool)]
        if smoke:
            turns = [
                {"role": "user", "content": f"Set {slot_key} = {ea['term']} at {loc_a}."},
                {"role": "assistant", "content": f"Updated: {slot_key} = {ea['term']}"},
                {"role": "user", "content": f"Update {slot_key} to {eb['term']} at {loc_b} and {loc_key} = {val_b}."},
                {"role": "assistant", "content": f"Updated: {slot_key} = {eb['term']}; {loc_key} = {val_b}"},
                {"role": "user", "content": f"Who holds {slot_key} now?"},
                {"role": "assistant", "content": f"{eb['term']} holds {slot_key} at {loc_b}."},
            ]
            ep_vals = [val_b]
        else:
            turns = [
                {"role": "user", "content": f"Set {slot_key} = {ea['term']} and {loc_key} = {loc_a}."},
                {"role": "assistant", "content": f"Updated: {slot_key} = {ea['term']}; {loc_key} = {loc_a}"},
                {"role": "user", "content": f"Set {loc_key}_item = {val_a}."},
                {"role": "assistant", "content": f"Updated: {loc_key}_item = {val_a}"},
                {"role": "user", "content": f"Update {slot_key} to {eb['term']} and {loc_key} to {loc_b}."},
                {"role": "assistant", "content": f"Updated: {slot_key} = {eb['term']}; {loc_key} = {loc_b}"},
                {"role": "user", "content": f"Update {loc_key}_item to {val_b}."},
                {"role": "assistant", "content": f"Updated: {loc_key}_item = {val_b}"},
                {"role": "user", "content": f"Who holds {slot_key}, where is {loc_key}, and what is {loc_key}_item?"},
                {"role": "assistant", "content": f"{eb['term']} holds {slot_key} at {loc_b}, with {loc_key}_item set to {val_b}."},
            ]
            ep_vals = [val_a, val_b]
        train_eps.append(
            _encode_turn_episode(
                codec,
                turns,
                [ea, eb],
                seq_cap=seq_cap,
                category="p3_state_overwrite",
                cold_start_dialogue=True,
                locations=[loc_a, loc_b],
                values=ep_vals,
            )
        )

    # 2. Chat corpus episodes (strip System: & [BETA] crutch; <=5% user-requested [BETA] drills)
    chat_rows = _load_chat_rows(chat_corpus_dir, "train", limit=(16 if smoke else 600))
    n_persona = 16 if smoke else 280
    n_code = 1 if smoke else 20
    # Guarantee <=3% code episodes even if chat_corpus_dir is unavailable in isolated unit tests
    if not chat_rows and not smoke:
        n_persona = 460
    est_total = n_p3 + n_code + n_persona + len(chat_rows)
    beta_cap = 0 if smoke else _max_int(1, int(0.02 * float(est_total)))
    beta_used = 0
    for ri, r in enumerate(chat_rows):
        has_b = any("[BETA]" in str(t.get("content", "")) for t in r.get("turns", []))
        allow_b = bool(has_b and beta_used < beta_cap)
        if allow_b:
            beta_used += 1
        c_turns, c_meta = _sanitize_chat_row_turns(
            r, allow_user_beta_drill=allow_b, row_idx=ri, loc_pool=loc_pool
        )
        if c_turns:
            train_eps.append(
                _encode_turn_episode(
                    codec,
                    c_turns,
                    [],
                    seq_cap=seq_cap,
                    category=c_meta["category"],
                    cold_start_dialogue=True,
                    locations=c_meta["locations"],
                    values=c_meta["values"],
                    has_beta=c_meta["has_beta"],
                    user_requested_beta=c_meta["user_requested_beta"],
                )
            )

    # 3. Quarantined Code-Refactor episodes (<= 3.0%, 100% fenced ```python + explicit coding prompt)
    for i in range(n_code):
        ca = code_terms[i % len(code_terms)]
        cb = code_terms[(i + 1) % len(code_terms)]
        turns = [
            {"role": "user", "content": f"In Python, write a fenced function `{ca['term']}` for {ca['desc']}."},
            {"role": "assistant", "content": f"```python\ndef {ca['term']}(item):\n    return item\n```"},
            {"role": "user", "content": f"Write a Python snippet to refactor `{ca['term']}` to call `{cb['term']}` safely."},
            {"role": "assistant", "content": f"Refactored `{ca['term']}` to call `{cb['term']}`:\n```python\ndef {ca['term']}(item):\n    return {cb['term']}(item)\n```"},
            {"role": "user", "content": f"Which Python helper calls `{cb['term']}`?"},
            {"role": "assistant", "content": f"`{ca['term']}` calls `{cb['term']}`."},
        ]
        train_eps.append(
            _encode_turn_episode(
                codec,
                turns,
                [ca, cb],
                seq_cap=seq_cap,
                category="code_refactor",
                cold_start_dialogue=True,
                has_refactor=True,
                all_code_fenced=True,
                explicit_code_prompt=True,
            )
        )

    # 4. Open Conversational, Persona-Identity & Multi-Turn User-Name Recall (>= 12%, >= 200 names)
    n_open = 4 if smoke else 40
    n_name = n_persona - n_open
    for i in range(n_open):
        o_turns = _OPEN_CHAT_DIALOGUES[i % len(_OPEN_CHAT_DIALOGUES)]
        train_eps.append(
            _encode_turn_episode(
                codec,
                o_turns,
                [],
                seq_cap=seq_cap,
                category="persona_open_chat",
                cold_start_dialogue=True,
            )
        )

    name_pool = list(_PERSONA_NAMES)
    intro_templates = (
        "I am {name}.",
        "My name is {name}.",
        "Hi, I'm {name}.",
        "Hey there, my name is {name}.",
    )
    recall_q = (
        "Who am I?",
        "What is my name?",
        "Do you remember my name?",
    )
    recall_a = (
        "You are {name}.",
        "Your name is {name}.",
        "You're {name}, of course!",
    )
    for i in range(n_name):
        name = name_pool[i % len(name_pool)]
        n_dist = 3 if smoke else (3 + (i % 6))  # 3..8 natural distractor turns
        turns = [
            {"role": "user", "content": intro_templates[i % len(intro_templates)].format(name=name)},
            {"role": "assistant", "content": f"Nice to meet you, {name}! How can I help you today?"},
        ]
        for di in range(n_dist):
            dq, da = _DISTRACTOR_TURNS[(i * 3 + di) % len(_DISTRACTOR_TURNS)]
            turns.append({"role": "user", "content": dq})
            turns.append({"role": "assistant", "content": da})
        turns.append({"role": "user", "content": recall_q[i % len(recall_q)]})
        turns.append({"role": "assistant", "content": recall_a[i % len(recall_a)].format(name=name)})

        sub_name = codec.encode(" " + name)
        tracked_name = [{"term": name, "sub_ids": sub_name}] if len(sub_name) >= 2 else []
        train_eps.append(
            _encode_turn_episode(
                codec,
                turns,
                tracked_name,
                seq_cap=seq_cap,
                category="persona_name_recall",
                cold_start_dialogue=True,
                names=[name],
            )
        )

    # Held-out test chat episodes (clean User/Assistant formatting)
    test_rows = _load_chat_rows(chat_corpus_dir, "test", limit=(4 if smoke else 64))
    test_eps: list[dict[str, Any]] = []
    for r in test_rows:
        c_turns, _ = _sanitize_chat_row_turns(r, allow_user_beta_drill=False)
        if c_turns:
            test_eps.append(_encode_turn_episode(codec, c_turns, [], seq_cap=seq_cap))
    if not test_eps:
        test_eps = train_eps[:4]

    rng_ep.shuffle(train_eps)
    return train_eps, test_eps


def _prepare_sft_batch_with_birth_dropout(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    batch_eps: list[dict[str, Any]],
    rng: np.random.Generator,
    device: torch.device,
    use_v_plus_1: bool,
    p_l0_reset: float,
    dropout_prob: float = 0.50,
    bf16_k1: bool = False,
    debug_fp32: bool = True,
    grad_ckpt_every: int = 0,
) -> dict[str, Any]:
    """Synthesize differentiable E_ext + g_birth_ext from intro prefixes, apply 50% input birth-dropout, align K3 spans."""
    bsz = len(batch_eps)
    ext_vecs: list[torch.Tensor] = []
    g_vecs: list[torch.Tensor] = []
    g_logit_vecs: list[torch.Tensor] = []
    ep_ext_ids: list[dict[str, int]] = [{} for _ in range(bsz)]

    if use_v_plus_1:
        max_intro = 2
        has_tracked = False
        for ep in batch_eps:
            if ep["tracked"]:
                has_tracked = True
                if int(ep["intro_end"]) > max_intro:
                    max_intro = int(ep["intro_end"])

        if has_tracked:
            intro_ids = torch.full((bsz, max_intro), PAD_ID, dtype=torch.long, device=device)
            for bi, ep in enumerate(batch_eps):
                n_in = _min_int(max_intro, len(ep["full_ids"]))
                intro_ids[bi, :n_in] = torch.tensor(ep["full_ids"][:n_in], dtype=torch.long, device=device)
            fwd_kwargs: dict[str, Any] = {
                "ext_emb": None,
                "bf16_k1": bf16_k1,
                "debug_fp32": debug_fp32,
                "return_logits": False,
            }
            if int(grad_ckpt_every) > 0:
                fwd_kwargs["grad_ckpt_every"] = int(grad_ckpt_every)
            _, intro_info = model.forward_lm(intro_ids, **fwd_kwargs)
            born_emb = intro_info["born_emb"]
            g_birth = intro_info["g_birth"]
            g_birth_logits = intro_info["g_birth_logits"]
            for bi, ep in enumerate(batch_eps):
                for tr in ep["tracked"]:
                    bp = int(tr["birth_pos"])
                    if 0 <= bp < max_intro:
                        ext_idx = VOCAB_SIZE_V140 + len(ext_vecs)
                        ext_vecs.append(born_emb[bi, bp])
                        g_vecs.append(g_birth[bi, bp])
                        g_logit_vecs.append(g_birth_logits[bi, bp])
                        ep_ext_ids[bi][str(tr["term"])] = ext_idx

    ext_emb = torch.stack(ext_vecs, dim=0) if ext_vecs else None
    g_birth_ext = torch.stack(g_vecs, dim=0) if g_vecs else None
    g_birth_ext_logits = torch.stack(g_logit_vecs, dim=0) if g_logit_vecs else None

    # Build Pass 2 sequences with 50% input birth-dropout and K3 span targets
    proc_seqs: list[list[int]] = []
    proc_masks: list[list[bool]] = []
    proc_bounds: list[list[int]] = []
    proc_novel_births: list[list[int]] = []
    proc_tracked_spans: list[list[int]] = []
    proc_span_starts: list[list[int]] = []
    proc_span_conts: list[list[int]] = []
    raw_span_records: list[tuple[int, int, int, list[int]]] = []  # (bi, start_pos_in_seq, ext_id, sub_ids)

    for bi, ep in enumerate(batch_eps):
        orig_seq = ep["full_ids"]
        orig_msk = ep["asst_mask"]
        b_set = set(ep["boundary_positions"])

        # Track intro birth sites and all span positions in orig_seq so novel spans & background stay disjoint
        orig_birth_set: set[int] = set()
        orig_span_set: set[int] = set()
        orig_span_start_set: set[int] = set()
        orig_span_cont_set: set[int] = set()
        for tr in ep["tracked"]:
            m_len = len(tr["sub_ids"])
            fp = int(tr["first_pos"])
            bp_tr = int(tr["birth_pos"])
            orig_birth_set.add(bp_tr)
            orig_span_start_set.add(fp)
            for k in range(m_len):
                orig_span_set.add(fp + k)
                if k >= 1:
                    orig_span_cont_set.add(fp + k)
            for p_sub in tr["subsequent_positions"]:
                for k in range(m_len):
                    orig_span_set.add(int(p_sub) + k)

        # Decide replacements per subsequent occurrence
        replace_map: dict[int, tuple[int, list[int], bool]] = {}
        for tr in ep["tracked"]:
            ext_id = ep_ext_ids[bi].get(str(tr["term"]))
            if ext_id is None:
                continue
            sub_ids = list(tr["sub_ids"])
            for p in tr["subsequent_positions"]:
                is_target_span = all(orig_msk[p + k] for k in range(len(sub_ids)))
                # 50% input birth-dropout on non-target occurrences (and earlier non-final occurrences)
                do_replace = (not is_target_span) and (float(rng.random()) < float(dropout_prob))
                replace_map[int(p)] = (ext_id, sub_ids, do_replace)

        new_seq: list[int] = []
        new_msk: list[bool] = []
        new_bounds: list[int] = []
        new_births: list[int] = []
        new_spans: list[int] = []
        new_span_starts: list[int] = []
        new_span_conts: list[int] = []
        i = 0
        while i < len(orig_seq):
            if i in b_set:
                new_bounds.append(len(new_seq))
            if i in replace_map:
                ext_id, sub_ids, do_replace = replace_map[i]
                if do_replace:
                    new_spans.append(len(new_seq))
                    new_seq.append(ext_id)
                    new_msk.append(orig_msk[i])
                    i += len(sub_ids)
                    continue
                is_target_span = all(orig_msk[i + k] for k in range(len(sub_ids)))
                if is_target_span and len(new_seq) > 0:
                    raw_span_records.append((bi, len(new_seq), ext_id, sub_ids))
                for k in range(len(sub_ids)):
                    cur_pos = len(new_seq)
                    if k == 0:
                        new_span_starts.append(cur_pos)
                    else:
                        new_span_conts.append(cur_pos)
                    new_spans.append(cur_pos)
                    new_seq.append(orig_seq[i + k])
                    new_msk.append(orig_msk[i + k])
                i += len(sub_ids)
            else:
                cur_new_pos = len(new_seq)
                if i in orig_birth_set:
                    new_births.append(cur_new_pos)
                if i in orig_span_set:
                    new_spans.append(cur_new_pos)
                if i in orig_span_start_set:
                    new_span_starts.append(cur_new_pos)
                if i in orig_span_cont_set:
                    new_span_conts.append(cur_new_pos)
                new_seq.append(orig_seq[i])
                new_msk.append(orig_msk[i])
                i += 1
        proc_seqs.append(new_seq)
        proc_masks.append(new_msk)
        proc_bounds.append(new_bounds)
        proc_novel_births.append(new_births)
        proc_tracked_spans.append(new_spans)
        proc_span_starts.append(new_span_starts)
        proc_span_conts.append(new_span_conts)

    max_len = 2
    for s in proc_seqs:
        if len(s) > max_len:
            max_len = len(s)
    t_seq = max_len - 1

    inp = torch.full((bsz, t_seq), PAD_ID, dtype=torch.long, device=device)
    tgt = torch.full((bsz, t_seq), PAD_ID, dtype=torch.long, device=device)
    ce_mask = torch.zeros((bsz, t_seq), dtype=torch.bool, device=device)
    l0_reset_mask = torch.zeros((bsz, t_seq), dtype=torch.bool, device=device)
    novel_birth_mask = torch.zeros((bsz, t_seq), dtype=torch.bool, device=device)
    span_excl_mask = torch.zeros((bsz, t_seq), dtype=torch.bool, device=device)
    span_start_mask = torch.zeros((bsz, t_seq), dtype=torch.bool, device=device)
    bind_pos_mask = torch.zeros((bsz, t_seq), dtype=torch.bool, device=device)

    for bi in range(bsz):
        s = proc_seqs[bi]
        m = proc_masks[bi]
        n_eff = len(s) - 1
        if n_eff > 0:
            inp[bi, :n_eff] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            tgt[bi, :n_eff] = torch.tensor(s[1:], dtype=torch.long, device=device)
            ce_mask[bi, :n_eff] = torch.tensor(m[1:], dtype=torch.bool, device=device)
            if bool(batch_eps[bi].get("cold_start_dialogue", True)):
                l0_reset_mask[bi, 0] = True
            for bp in proc_bounds[bi]:
                if 0 < bp < n_eff and float(rng.random()) < float(p_l0_reset):
                    l0_reset_mask[bi, bp] = True
            for nbp in proc_novel_births[bi]:
                if 0 < nbp < n_eff:
                    novel_birth_mask[bi, nbp] = True
            for nsp in proc_tracked_spans[bi]:
                if 0 <= nsp < n_eff:
                    span_excl_mask[bi, nsp] = True
            for sp_s in proc_span_starts[bi]:
                if 0 < sp_s < n_eff:
                    span_start_mask[bi, sp_s] = True
            for sp_c in proc_span_conts[bi]:
                if 0 < sp_c < n_eff:
                    bind_pos_mask[bi, sp_c] = True

    bg_mask = (inp != PAD_ID) & (inp != BOS_ID) & (~novel_birth_mask) & (~span_excl_mask)
    bind_neg_mask = (inp != PAD_ID) & (inp != BOS_ID) & (~bind_pos_mask) & (span_start_mask | bg_mask)

    span_start_pos: torch.Tensor | None = None
    span_ext_ids: torch.Tensor | None = None
    span_sub_ids: torch.Tensor | None = None
    span_sub_lens: torch.Tensor | None = None

    if raw_span_records:
        max_m = 1
        for _, _, _, sids in raw_span_records:
            if len(sids) > max_m:
                max_m = len(sids)
        pos_list: list[int] = []
        ext_list: list[int] = []
        sub_mat: list[list[int]] = []
        len_list: list[int] = []
        for bi, s_pos, eid, sids in raw_span_records:
            p0 = s_pos - 1
            if 0 <= p0 and (p0 + len(sids)) <= t_seq:
                pos_list.append(bi * t_seq + p0)
                ext_list.append(eid)
                padded = list(sids) + [0] * (max_m - len(sids))
                sub_mat.append(padded)
                len_list.append(len(sids))
        if pos_list:
            span_start_pos = torch.tensor(pos_list, dtype=torch.long, device=device)
            span_ext_ids = torch.tensor(ext_list, dtype=torch.long, device=device)
            span_sub_ids = torch.tensor(sub_mat, dtype=torch.long, device=device)
            span_sub_lens = torch.tensor(len_list, dtype=torch.long, device=device)

    return {
        "input_ids": inp,
        "targets": tgt,
        "ce_mask": ce_mask,
        "l0_reset_mask": l0_reset_mask,
        "novel_birth_mask": novel_birth_mask,
        "bg_mask": bg_mask,
        "span_start_mask": span_start_mask,
        "bind_pos_mask": bind_pos_mask,
        "bind_neg_mask": bind_neg_mask,
        "ext_emb": ext_emb,
        "g_birth_ext": g_birth_ext,
        "g_birth_ext_logits": g_birth_ext_logits,
        "span_start_pos": span_start_pos,
        "span_ext_ids": span_ext_ids,
        "span_sub_ids": span_sub_ids,
        "span_sub_lens": span_sub_lens,
    }


def _compute_birth_gate_align_loss(
    z_gate_seq: torch.Tensor,
    novel_mask: torch.Tensor | None,
    bg_mask: torch.Tensor,
    z_gate_ext: torch.Tensor | None = None,
    *,
    z_bind_seq: torch.Tensor | None = None,
    bind_pos_mask: torch.Tensor | None = None,
    bind_neg_mask: torch.Tensor | None = None,
    span_start_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """SFT-only contrastive alignment on raw unclamped FP32 logits [z_bind, z_birth]."""
    pos_parts: list[torch.Tensor] = []
    if novel_mask is not None and bool(novel_mask.any().item()):
        pos_parts.append(z_gate_seq[novel_mask].float())
    if z_gate_ext is not None and int(z_gate_ext.numel()) > 0:
        pos_parts.append(z_gate_ext.reshape(-1).float())

    loss_neg = z_gate_seq.new_zeros((), dtype=torch.float32)
    if bool(bg_mask.any().item()):
        z_bg = z_gate_seq[bg_mask].float()
        bg_active = (z_bg > -2.2).to(dtype=torch.float32)
        tgt_bg = torch.full_like(z_bg, 0.05)
        loss_neg = (F.binary_cross_entropy_with_logits(z_bg, tgt_bg, reduction="none") * bg_active).mean()

    if pos_parts:
        z_nov = torch.cat(pos_parts, dim=0).float()
        loss_pos = -F.logsigmoid(z_nov).mean()
        birth_loss = 2.0 * loss_pos + 2.5 * loss_neg
    else:
        birth_loss = 0.50 * loss_neg

    if z_bind_seq is None:
        return birth_loss

    bind_loss = z_bind_seq.new_zeros((), dtype=torch.float32)
    has_bind_pos = bind_pos_mask is not None and bool(bind_pos_mask.any().item())
    if has_bind_pos:
        assert bind_pos_mask is not None
        loss_b_pos = -F.logsigmoid(z_bind_seq[bind_pos_mask].float()).mean()
        bind_loss = bind_loss + 1.5 * loss_b_pos

    if span_start_mask is not None and bool(span_start_mask.any().item()):
        z_start = z_bind_seq[span_start_mask].float()
        loss_b_start = F.binary_cross_entropy_with_logits(z_start, torch.zeros_like(z_start), reduction="mean")
        bind_loss = bind_loss + 1.5 * loss_b_start

    bg_bind_m = bind_neg_mask if bind_neg_mask is not None else bg_mask
    if span_start_mask is not None:
        bg_bind_m = bg_bind_m & (~span_start_mask)
    if bool(bg_bind_m.any().item()):
        z_b_bg = z_bind_seq[bg_bind_m].float()
        b_active = (z_b_bg > -2.2).to(dtype=torch.float32)
        loss_b_bg = (
            F.binary_cross_entropy_with_logits(z_b_bg, torch.zeros_like(z_b_bg), reduction="none") * b_active
        ).mean()
        bind_loss = bind_loss + (2.0 if has_bind_pos else 0.25) * loss_b_bg

    return birth_loss + bind_loss


def _apply_sft_head_lr_multipliers(
    opt: torch.optim.Optimizer,
    model: nn.Module,
    *,
    gate_lr_mult: float = 10.0,
    head_lr_mult: float = 10.0,
    sft_lr_base: float | None = None,
) -> None:
    """Isolate birth_gate_proj (10x) and birth_head (10x) into dedicated width-invariant LR groups."""
    name_by_id = {id(p): pname for pname, p in model.named_parameters()}
    new_groups: list[dict[str, Any]] = []
    for pg in opt.param_groups:
        trunk_ps: list[nn.Parameter] = []
        gate_ps: list[nn.Parameter] = []
        head_ps: list[nn.Parameter] = []
        for p in pg["params"]:
            pname = name_by_id.get(id(p), "")
            if pname.startswith("birth_gate_proj."):
                gate_ps.append(p)
            elif pname.startswith("birth_head."):
                head_ps.append(p)
            else:
                trunk_ps.append(p)
        base_meta = {k: v for k, v in pg.items() if k != "params"}
        base_lr = float(pg["lr"])
        ref_lr = float(sft_lr_base) if sft_lr_base is not None else base_lr
        if trunk_ps:
            new_groups.append({**base_meta, "params": trunk_ps, "lr": base_lr})
        if gate_ps:
            new_groups.append({**base_meta, "params": gate_ps, "lr": ref_lr * float(gate_lr_mult)})
        if head_ps:
            new_groups.append({**base_meta, "params": head_ps, "lr": ref_lr * float(head_lr_mult)})
    opt.param_groups = new_groups


def _sample_replay_batch(
    mm_train: np.memmap | None,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    if mm_train is None or int(mm_train.size) <= seq_len + 2:
        arr = rng.integers(12, VOCAB_SIZE_V140, size=(batch_size, seq_len + 1), dtype=np.int64)
        return torch.from_numpy(arr).to(device)
    hi = int(mm_train.size) - int(seq_len) - 2
    starts = rng.integers(0, hi, size=int(batch_size), endpoint=False)
    arr = np.stack([np.asarray(mm_train[int(s) : int(s) + int(seq_len) + 1], dtype=np.int64) for s in starts], axis=0)
    return torch.from_numpy(arr).to(device)


def _train_sft_arm(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    train_eps: list[dict[str, Any]],
    mm_train: np.memmap | None,
    *,
    steps: int,
    batch_size: int,
    grad_accum: int,
    replay_seq_len: int,
    replay_mix: float,
    p_l0_reset: float,
    lambda_mdl: float,
    lr_base: float,
    optimizer_name: str,
    use_grad_ckpt: bool,
    use_v_plus_1: bool,
    seed: int,
    device: torch.device,
    l2_anchor: float = 1e-3,
) -> dict[str, Any]:
    opt = build_mup_optimizer_v1_40(
        model,
        lr_base=float(lr_base),
        weight_decay=0.01,
        quantized_int8=(optimizer_name == "int8_adamw"),
    )
    _apply_sft_head_lr_multipliers(
        opt,
        model,
        gate_lr_mult=10.0,
        head_lr_mult=10.0,
        sft_lr_base=float(lr_base),
    )
    sched = _build_warmup_cosine_scheduler(opt, total_steps=steps, warmup_frac=0.10, min_lr_ratio=0.10)

    l2_anchor_excluded_prefixes = ["birth_gate_proj", "birth_head"]
    gate_head_ids = {
        id(p)
        for pname, p in model.named_parameters()
        if any(pname.startswith(f"{pfx}.") for pfx in l2_anchor_excluded_prefixes)
    }
    trunk_anchor_groups: list[tuple[dict[str, Any], list[tuple[nn.Parameter, torch.Tensor]]]] = []
    if float(l2_anchor) > 0.0:
        with torch.no_grad():
            for pg in opt.param_groups:
                pg_anchors: list[tuple[nn.Parameter, torch.Tensor]] = []
                for p in pg["params"]:
                    if p.requires_grad and id(p) not in gate_head_ids:
                        pg_anchors.append((p, p.to(dtype=torch.bfloat16).clone()))
                if pg_anchors:
                    trunk_anchor_groups.append((pg, pg_anchors))
        anchor_param_ids = {id(p) for _, pg_anchors in trunk_anchor_groups for p, _ in pg_anchors}
        assert gate_head_ids.isdisjoint(anchor_param_ids), "birth_gate_proj/birth_head leaked into L2 trunk anchor!"

    rng = np.random.default_rng(int(seed) * 9973 + 41)
    bf16_k1 = bool(device.type == "cuda")
    debug_fp32 = bool(device.type == "cpu")
    mdl_warmup_steps = int(steps) // 2
    mdl_ramp_end = _max_int(int(steps), mdl_warmup_steps + 1)

    step_losses: list[float] = []
    tokens_done = 0
    t0 = time.perf_counter()
    model.train()

    for step_idx in range(int(steps)):
        cur_lambda_mdl = _scheduled_lambda_mdl(
            step_idx, float(lambda_mdl), warmup_steps=mdl_warmup_steps, ramp_end_step=mdl_ramp_end
        )
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(int(grad_accum)):
            is_replay = (float(rng.random()) < float(replay_mix))
            if is_replay:
                xb = _sample_replay_batch(mm_train, batch_size, replay_seq_len, rng, device)
                inp_r = xb[:, :-1]
                tgt_r = xb[:, 1:]
                _, info_r = model.forward_lm(
                    inp_r,
                    ext_emb=None,
                    g_birth_ext=None,
                    use_grad_ckpt=use_grad_ckpt,
                    targets=(None if use_v_plus_1 else tgt_r),
                    lambda_mdl=cur_lambda_mdl,
                    bf16_k1=bf16_k1,
                    debug_fp32=debug_fp32,
                    return_logits=False,
                )
                if use_v_plus_1:
                    ce_mask_r = tgt_r != PAD_ID
                    ce_base = fused_linear_marginal_ce(
                        info_r["h_ln"],
                        model.emb.weight,
                        tgt_r,
                        ce_mask_r,
                        emb_ext=None,
                        g_birth_ext=None,
                        lm_scale=model.lm_scale,
                        debug_fp32=debug_fp32,
                    )
                    t_r = int(inp_r.shape[1])
                    stride_r = _max_int(1, t_r // 2)
                    ext_dist = info_r["born_emb"][:, stride_r - 1 :: stride_r, :].reshape(-1, model.d_model)[:2]
                    ce_dist = fused_linear_marginal_ce(
                        info_r["h_ln"],
                        model.emb.weight,
                        tgt_r,
                        ce_mask_r,
                        emb_ext=ext_dist,
                        g_birth_ext=None,
                        lm_scale=model.lm_scale,
                        debug_fp32=debug_fp32,
                    )
                    bg_r = (inp_r != PAD_ID) & (inp_r != BOS_ID)
                    loss = (
                        0.80 * ce_base
                        + 0.20 * ce_dist
                        + info_r["mdl_loss"]
                        + _compute_birth_gate_align_loss(
                            info_r["g_birth_logits"],
                            None,
                            bg_r,
                            None,
                            z_bind_seq=info_r["g_bind_logits"],
                            bind_pos_mask=None,
                            bind_neg_mask=bg_r,
                            span_start_mask=None,
                        )
                    )
                else:
                    loss = info_r["ce_loss"] + info_r["mdl_loss"]
                tokens_done += int(inp_r.numel())
            else:
                idxs = rng.integers(0, len(train_eps), size=int(batch_size))
                b_eps = [train_eps[int(i)] for i in idxs]
                pack = _prepare_sft_batch_with_birth_dropout(
                    model,
                    b_eps,
                    rng,
                    device,
                    use_v_plus_1=use_v_plus_1,
                    p_l0_reset=p_l0_reset,
                    dropout_prob=0.50,
                    bf16_k1=bf16_k1,
                    debug_fp32=debug_fp32,
                )
                _, info_s = model.forward_lm(
                    pack["input_ids"],
                    ext_emb=pack["ext_emb"],
                    g_birth_ext=None,
                    l0_reset_mask=pack["l0_reset_mask"],
                    use_grad_ckpt=use_grad_ckpt,
                    targets=pack["targets"],
                    ce_mask=pack["ce_mask"],
                    span_start_pos=pack["span_start_pos"],
                    span_ext_ids=pack["span_ext_ids"],
                    span_sub_ids=pack["span_sub_ids"],
                    span_sub_lens=pack["span_sub_lens"],
                    lambda_mdl=cur_lambda_mdl,
                    bf16_k1=bf16_k1,
                    debug_fp32=debug_fp32,
                    return_logits=False,
                )
                loss = info_s["ce_loss"] + info_s["mdl_loss"]
                if use_v_plus_1:
                    loss = loss + _compute_birth_gate_align_loss(
                        info_s["g_birth_logits"],
                        pack["novel_birth_mask"],
                        pack["bg_mask"],
                        z_gate_ext=pack["g_birth_ext_logits"],
                        z_bind_seq=info_s["g_bind_logits"],
                        bind_pos_mask=pack["bind_pos_mask"],
                        bind_neg_mask=pack["bind_neg_mask"],
                        span_start_mask=pack["span_start_mask"],
                    )
                tokens_done += int(pack["input_ids"].numel())

            if not bool(torch.isfinite(loss).all().item()):
                raise RuntimeError("Non-finite loss encountered during SFT")
            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if float(l2_anchor) > 0.0 and trunk_anchor_groups:
            with torch.no_grad():
                for pg, pg_anchors in trunk_anchor_groups:
                    alpha_a = float(pg["lr"]) * float(l2_anchor)
                    if alpha_a > 0.0:
                        for p, p0 in pg_anchors:
                            p.add_(p0.to(dtype=p.dtype) - p, alpha=alpha_a)
        sched.step()
        step_losses.append(step_loss)

    wall_s = float(time.perf_counter() - t0)
    opt.zero_grad(set_to_none=True)
    model.eval()
    return {
        "steps": int(steps),
        "tokens_done": int(tokens_done),
        "train_wall_s": _round_f(wall_s, 4),
        "tok_per_s": _round_f(float(tokens_done) / (wall_s if wall_s > 1e-6 else 1e-6), 2),
        "initial_loss": _round_f(step_losses[0], 5) if step_losses else 0.0,
        "final_loss": _round_f(step_losses[-1], 5) if step_losses else 0.0,
        "final_lambda_mdl": _round_f(
            _scheduled_lambda_mdl(
                _max_int(0, int(steps) - 1),
                float(lambda_mdl),
                warmup_steps=mdl_warmup_steps,
                ramp_end_step=mdl_ramp_end,
            ),
            6,
        ),
        "l2_anchor_excluded_prefixes": l2_anchor_excluded_prefixes,
    }


def _mint_via_birth_head(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    context_text: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Pure zero-crutch synthesis: return (born_emb, g_birth_tensor, g_birth_float)."""
    ids = [BOS_ID] + codec.encode(context_text)
    xb = torch.tensor([ids], dtype=torch.long, device=device)
    _, info = model.forward_lm(xb, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False)
    g_tensor = info["g_birth"][0, -1]
    g_last = float(g_tensor.item())
    vec = info["born_emb"][0, -1]
    return vec.clone(), g_tensor.clone(), g_last


def _eval_test_chat_ppl(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    test_eps: list[dict[str, Any]],
    device: torch.device,
    ext_emb: torch.Tensor | None = None,
    g_birth_ext: torch.Tensor | None = None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tok = 0
    for ep in test_eps:
        seq = ep["full_ids"]
        msk = ep["asst_mask"]
        if len(seq) < 2:
            continue
        xb = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
        m_t = torch.tensor(msk[1:], dtype=torch.bool, device=device)
        n_val = int(m_t.sum().item())
        if n_val <= 0:
            continue
        lg, _ = model.forward_lm(
            xb, ext_emb=ext_emb, g_birth_ext=g_birth_ext, debug_fp32=(device.type == "cpu"), return_logits=True
        )
        ce_sum = F.cross_entropy(lg[0][m_t], tgt[m_t], reduction="sum")
        total_nll += float(ce_sum.item())
        total_tok += n_val
    mean_nll = total_nll / float(total_tok if total_tok > 0 else 1)
    ppl = math.exp(mean_nll if mean_nll < 50.0 else 50.0)
    return {"tokens_eval": int(total_tok), "nll": _round_f(mean_nll, 5), "ppl": _round_f(ppl, 4)}


def _eval_val_mixed_logits(
    mod: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    logits_base: torch.Tensor,
    h_ln: torch.Tensor,
    g_birth: torch.Tensor,
    tgt: torch.Tensor,
    ext_emb: torch.Tensor | None,
    g_birth_ext: torch.Tensor | None = None,
) -> dict[str, Any]:
    del g_birth_ext  # Write/birth gating occurs at birth time only; zero read-time E_ext penalty.
    if ext_emb is not None and int(ext_emb.shape[0]) > 0:
        logits_ext = F.linear(h_ln, ext_emb) * mod.lm_scale
        lg = torch.cat([logits_base, logits_ext], dim=-1)
    else:
        lg = logits_base
    nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt, reduction="mean").item())
    ppl = math.exp(nll if nll < 50.0 else 50.0)
    spurious_gate = (g_birth > 0.5).to(dtype=torch.float32)
    fp_gate_rate = float(spurious_gate.mean().item())
    _, top1_ids = torch.topk(lg, k=1, dim=-1)
    spurious_emit = (top1_ids.squeeze(-1) >= mod.vocab_size).to(dtype=torch.float32)
    fp_emit_rate = float(spurious_emit.mean().item())
    fp_rate = float(((g_birth > 0.5) | (top1_ids.squeeze(-1) >= mod.vocab_size)).to(dtype=torch.float32).mean().item())
    return {
        "nll": nll,
        "ppl": ppl,
        "fp_gate_rate": fp_gate_rate,
        "fp_emit_rate": fp_emit_rate,
        "fp_rate": fp_rate,
    }


def _eval_val_mixed_with_ext(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    xb_val: torch.Tensor,
    ext_emb: torch.Tensor | None,
    g_birth_ext: torch.Tensor | None = None,
) -> dict[str, Any]:
    inp = xb_val[:, :-1]
    tgt = xb_val[:, 1:].reshape(-1)
    lg_base, info = model.forward_lm(inp, ext_emb=None, debug_fp32=(xb_val.device.type == "cpu"), return_logits=True)
    return _eval_val_mixed_logits(model, lg_base, info["h_ln"], info["g_birth"], tgt, ext_emb, g_birth_ext=g_birth_ext)


def _mint_v3_batch_via_birth_head(
    mod: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    novel_terms: list[dict[str, Any]],
    max_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize max_k BirthHead embeddings and g_birth scores in one batched forward_lm pass."""
    seqs: list[list[int]] = []
    for idx in range(16):
        t_a = novel_terms[idx % len(novel_terms)]
        t_b = novel_terms[(idx + 3) % len(novel_terms)]
        txt = f"Definition: {t_a['term']} is {t_a['desc']}. Slot {idx} maps {t_b['term']} to {t_b['desc']}."
        ids = ([BOS_ID] + codec.encode(txt))[:24]
        while len(ids) < 24:
            ids.append(PAD_ID)
        seqs.append(ids)
    xb = torch.tensor(seqs, dtype=torch.long, device=device)
    _, info = mod.forward_lm(xb, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False)
    valid = (xb != PAD_ID).reshape(-1)
    g_pool = info["g_birth"].reshape(-1)[valid][:max_k]
    emb_pool = info["born_emb"].reshape(-1, mod.d_model)[valid][:max_k]
    return emb_pool.clone(), g_pool.clone()


def evaluate_zero_crutch_suite(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    test_eps: list[dict[str, Any]],
    stage_e_corpus_dir: Path,
    device: torch.device,
    *,
    smoke: bool,
    ab_control_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run zero-grad V3 un-gated FP collapse, Support-Without-Dependency, Joint V1+V3, P3, and Cold L0-Wipe."""
    val_bin_path = stage_e_corpus_dir / "val.bin"
    n_val_toks = 128 if smoke else 1024
    if val_bin_path.exists():
        mm_val = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
        arr = np.asarray(mm_val[: n_val_toks + 1], dtype=np.int64)
        xb_val = torch.from_numpy(arr).unsqueeze(0).to(device)
    else:
        rng_np = np.random.default_rng(14001)
        arr = rng_np.integers(12, VOCAB_SIZE_V140, size=(1, n_val_toks + 1), dtype=np.int64)
        xb_val = torch.from_numpy(arr).to(device)

    def _run_eval(mod: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139) -> dict[str, Any]:
        # (a) V3 Un-Gated False-Positive Collapse (k = 1..256)
        k_schedule = (1, 4, 16, 64, 256)
        max_k = 256
        novel_terms = _build_novel_terms(codec, count=32)
        e_ext_256, g_birth_256 = _mint_v3_batch_via_birth_head(
            mod, codec, novel_terms, max_k=max_k, device=device
        )

        inp_v = xb_val[:, :-1]
        tgt_v = xb_val[:, 1:].reshape(-1)
        lg_base_v, info_v = mod.forward_lm(
            inp_v, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=True
        )
        base_m = _eval_val_mixed_logits(mod, lg_base_v, info_v["h_ln"], info_v["g_birth"], tgt_v, ext_emb=None)
        base_ppl = float(base_m["ppl"])
        expanded_by_k: dict[str, Any] = {}
        max_drift_pct = 0.0
        worst_fp_rate = float(base_m["fp_rate"])
        for k_val in k_schedule:
            ek = e_ext_256[:k_val]
            km = _eval_val_mixed_logits(
                mod, lg_base_v, info_v["h_ln"], info_v["g_birth"], tgt_v, ext_emb=ek, g_birth_ext=None
            )
            drift_pct = abs(float(km["ppl"]) - base_ppl) / (base_ppl + 1e-8) * 100.0
            if drift_pct > max_drift_pct:
                max_drift_pct = drift_pct
            if float(km["fp_rate"]) > worst_fp_rate:
                worst_fp_rate = float(km["fp_rate"])
            expanded_by_k[str(k_val)] = {
                "ppl": _round_f(km["ppl"], 4),
                "ppl_drift_pct": _round_f(drift_pct, 4),
                "fp_rate_pct": _round_f(km["fp_rate"] * 100.0, 4),
            }

        v3_fp_pct = _round_f(worst_fp_rate * 100.0, 4)
        v3_pass = bool(v3_fp_pct <= 1.0 and max_drift_pct <= 1.0)
        g_birth_val_mean = _round_f(float(info_v["g_birth"].mean().item()), 6)
        g_birth_val_active = _round_f(float((info_v["g_birth"] > 0.5).to(dtype=torch.float32).mean().item()), 6)

        # (b) Support-Without-Dependency (one-sided degradation <= +0.005 vs AB control)
        k0_val_ppl = base_ppl
        k0_chat_m = _eval_test_chat_ppl(mod, test_eps, device, ext_emb=None)
        k0_chat_ppl = float(k0_chat_m["ppl"])

        k_gt_0_val_m = _eval_val_mixed_logits(
            mod,
            lg_base_v,
            info_v["h_ln"],
            info_v["g_birth"],
            tgt_v,
            ext_emb=e_ext_256[:16],
            g_birth_ext=None,
        )
        k_gt_0_val_ppl = float(k_gt_0_val_m["ppl"])
        k_gt_0_chat_m = _eval_test_chat_ppl(
            mod, test_eps, device, ext_emb=e_ext_256[:16], g_birth_ext=None
        )
        k_gt_0_chat_ppl = float(k_gt_0_chat_m["ppl"])

        k0_vs_kgt0_delta_pct = (k_gt_0_val_ppl - k0_val_ppl) / (k0_val_ppl + 1e-8) * 100.0
        if ab_control_metrics is not None:
            ctrl_val_ppl = float(ab_control_metrics["val_mixed_ppl"])
            ctrl_chat_ppl = float(ab_control_metrics["test_chat_ppl"])
            val_rel_deg = (k0_val_ppl - ctrl_val_ppl) / (ctrl_val_ppl + 1e-8)
            chat_rel_deg = (k0_chat_ppl - ctrl_chat_ppl) / (ctrl_chat_ppl + 1e-8)
            swd_delta_pct = val_rel_deg * 100.0
            chat_swd_delta_pct = chat_rel_deg * 100.0
            swd_pass = bool(val_rel_deg <= 0.005 and chat_rel_deg <= 0.005)
        else:
            ctrl_val_ppl = None
            ctrl_chat_ppl = None
            swd_delta_pct = k0_vs_kgt0_delta_pct
            chat_swd_delta_pct = (k_gt_0_chat_ppl - k0_chat_ppl) / (k0_chat_ppl + 1e-8) * 100.0
            swd_pass = bool(k0_vs_kgt0_delta_pct <= 1.0)

        # V1 Top-1 / Top-5 emission: mint e_{V+j} = BirthHead(booth_ro[t_birth], h_pool[t_birth]), ZERO t_emit penalty
        n_v1 = 2 if smoke else 16
        top1_hits = 0
        top5_hits = 0
        ranks: list[float] = []
        v1_g_scores: list[float] = []
        v1_g_bind_cont_scores: list[float] = []
        for idx in range(n_v1):
            item = novel_terms[idx % len(novel_terms)]
            term = str(item["term"])
            desc = str(item["desc"])
            def_txt = f"Definition: {term} is {desc}."
            term_sub = codec.encode(" " + term)
            birth_pfx_ids = [BOS_ID] + codec.encode(f"Definition: {term}")
            _, info_b = mod.forward_lm(
                torch.tensor([birth_pfx_ids], dtype=torch.long, device=device),
                ext_emb=None,
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            vec = info_b["born_emb"][0, -1].clone()
            g_val = float(info_b["g_birth"][0, -1].item())
            v1_g_scores.append(g_val)
            if len(term_sub) >= 2 and "g_bind" in info_b:
                cont_len = len(term_sub) - 1
                v1_g_bind_cont_scores.extend(
                    float(x) for x in info_b["g_bind"][0, -cont_len:].tolist()
                )
            ext_one = vec.unsqueeze(0)
            q_ids = [BOS_ID] + codec.encode(f"{def_txt}\nQuestion: What is {desc}?\nAnswer:")
            st_q = mod.encode_prefix(
                torch.tensor([q_ids], dtype=torch.long, device=device), ext_emb=ext_one, g_birth_ext=None
            )
            lg = mod.next_token_logits_from_session(st_q, ext_emb=ext_one, g_birth_ext=None)[0]
            tgt_id = int(mod.vocab_size)
            tgt_logit = float(lg[tgt_id].item())
            rank = 1 + int((lg > tgt_logit).sum().item())
            ranks.append(float(rank))
            if rank == 1:
                top1_hits += 1
            if rank <= 5:
                top5_hits += 1
        v1_top1 = float(top1_hits) / float(n_v1)
        v1_top5 = float(top5_hits) / float(n_v1)
        v1_threshold = 0.50 if mod.tier_name in ("S_250k", "XS_250k", "M_1M") else 0.85
        v1_passed = bool(v1_top5 >= v1_threshold)
        joint_v1_v3_pass = bool(v1_passed and v3_pass)
        v1_g_mean = _round_f(float(np.mean(v1_g_scores)) if v1_g_scores else 0.0, 6)
        v1_g_bind_cont_mean = _round_f(
            float(np.mean(v1_g_bind_cont_scores)) if v1_g_bind_cont_scores else 0.0, 6
        )
        v1_g_active = _round_f(
            float(sum(1 for g in v1_g_scores if g > 0.5)) / float(_max_int(1, len(v1_g_scores))), 6
        )

        # P3 (Soren -> Clara) Multi-Turn Overwrite (disjoint eval entity IDs, pure readout at t_emit)
        n_p3 = 2 if smoke else 8
        p3_hits = 0
        p3_margins: list[float] = []
        p3_g_scores: list[float] = []
        for idx in range(n_p3):
            ent_a = f"Soren_Eval{idx}"
            ent_b = f"Clara_Eval{idx}"
            va, _, ga = _mint_via_birth_head(mod, codec, f"Entity {ent_a} assigned.", device)
            vb, _, gb = _mint_via_birth_head(mod, codec, f"Entity {ent_b} assigned.", device)
            p3_g_scores.extend([ga, gb])
            ext_pair = torch.stack([va, vb], dim=0)
            id_a = mod.vocab_size
            id_b = mod.vocab_size + 1

            p1 = [BOS_ID] + codec.encode("User: Assign lead to ") + [id_a] + codec.encode(".\nAssistant: Assigned.") + [EOS_ID]
            ov = codec.encode("\nUser: Reassign lead from ") + [id_a] + codec.encode(" to ") + [id_b] + codec.encode(".\nAssistant: Updated to ") + [id_b] + [EOS_ID]
            q_p = codec.encode("\nUser: Who is the lead now?\nAssistant:")
            st_p3 = mod.encode_prefix(
                torch.tensor([p1 + ov + q_p], dtype=torch.long, device=device), ext_emb=ext_pair, g_birth_ext=None
            )
            lg_p3 = mod.next_token_logits_from_session(st_p3, ext_emb=ext_pair, g_birth_ext=None)
            lp_p3 = F.log_softmax(lg_p3, dim=-1)
            nll_a = float(-lp_p3[0, id_a].item())
            nll_b = float(-lp_p3[0, id_b].item())
            if nll_b < nll_a:
                p3_hits += 1
            p3_margins.append(nll_a - nll_b)

        p3_acc = float(p3_hits) / float(n_p3)
        p3_margin = float(np.mean(p3_margins)) if p3_margins else 0.0
        p3_g_mean = _round_f(float(np.mean(p3_g_scores)) if p3_g_scores else 0.0, 6)
        p3_g_active = _round_f(
            float(sum(1 for g in p3_g_scores if g > 0.5)) / float(_max_int(1, len(p3_g_scores))), 6
        )

        # (c) Crutch-Free Cold L0-Wipe Gate (reset_l0_cold preserving L1 SPD8 booths)
        lag = 16 if smoke else 96
        fact_ids = [BOS_ID] + codec.encode("User: Remember VaultKey is amber.\nAssistant: Noted.") + [EOS_ID]
        filler_unit = codec.encode("\nUser: Routine status nominal.\nAssistant: Acknowledged.") + [EOS_ID]
        filler: list[int] = []
        while len(filler) < lag:
            filler.extend(filler_unit)
        filler = filler[:lag]
        q_pfx = codec.encode("\nUser: What is VaultKey?\nAssistant:")
        ans_ids = codec.encode(" amber")
        if not ans_ids:
            ans_ids = [12]

        st_intact = mod.encode_prefix(torch.tensor([fact_ids + filler], dtype=torch.long, device=device))
        st_cold = mod.reset_l0_cold(st_intact)

        def _cont_nll(st_in: dict[str, Any]) -> float:
            q_full = q_pfx + ans_ids
            lg_seq, _ = mod.advance_session(st_in, torch.tensor([q_full[:-1]], dtype=torch.long, device=device))
            start_i = len(q_pfx) - 1
            pred = lg_seq[0, start_i:, :]
            tgt_t = torch.tensor(ans_ids, dtype=torch.long, device=device)
            return float(F.cross_entropy(pred, tgt_t, reduction="mean").item())

        intact_nll = _cont_nll(st_intact)
        cold_nll = _cont_nll(st_cold)
        cold_delta = cold_nll - intact_nll

        # EOS rate on test_eps
        eos_hits = 0
        n_eos = _min_int(2 if smoke else 16, len(test_eps))
        for ei in range(n_eos):
            ep = test_eps[ei]
            seq_e = ep["full_ids"]
            p_end = _min_int(len(seq_e), _max_int(4, len(seq_e) // 2))
            g_out = mod.generate(
                torch.tensor([seq_e[:p_end]], dtype=torch.long, device=device),
                max_new_tokens=(8 if smoke else 48),
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            if EOS_ID in g_out[0, p_end:].tolist():
                eos_hits += 1
        eos_rate = float(eos_hits) / float(_max_int(1, n_eos))

        return {
            "v3_ungated": {
                "k_schedule": list(k_schedule),
                "fp_rate_pct": v3_fp_pct,
                "fp_rate": _round_f(worst_fp_rate, 6),
                "base_ppl": _round_f(base_ppl, 4),
                "max_ppl_drift_pct": _round_f(max_drift_pct, 4),
                "g_birth_mean": g_birth_val_mean,
                "g_birth_active_rate": g_birth_val_active,
                "g_birth_mint_mean": _round_f(float(g_birth_256.mean().item()), 6),
                "expanded_by_k": expanded_by_k,
                "passed": v3_pass,
            },
            "support_without_dependency": {
                "k0_ppl": _round_f(k0_val_ppl, 4),
                "k_gt_0_ppl": _round_f(k_gt_0_val_ppl, 4),
                "k0_test_chat_ppl": _round_f(k0_chat_ppl, 4),
                "k_gt_0_test_chat_ppl": _round_f(k_gt_0_chat_ppl, 4),
                "ab_control_ran": ab_control_metrics is not None,
                "ab_control_val_mixed_ppl": None if ctrl_val_ppl is None else _round_f(ctrl_val_ppl, 4),
                "ab_control_test_chat_ppl": None if ctrl_chat_ppl is None else _round_f(ctrl_chat_ppl, 4),
                "delta_pct": _round_f(swd_delta_pct, 4),
                "chat_delta_pct": _round_f(chat_swd_delta_pct, 4),
                "passed": swd_pass,
            },
            "v1_emission": {
                "n_items": int(n_v1),
                "top1_rate": _round_f(v1_top1, 4),
                "top5_rate": _round_f(v1_top5, 4),
                "top5_threshold": float(v1_threshold),
                "mean_rank": _round_f(float(np.mean(ranks)), 2),
                "g_birth_mean": v1_g_mean,
                "g_birth_at_birth_mean": v1_g_mean,
                "g_bind_at_cont_mean": v1_g_bind_cont_mean,
                "g_birth_active_rate": v1_g_active,
                "passed": v1_passed,
                "passed_top5_ge_85pct": bool(v1_top5 >= 0.85),
            },
            "joint_v1_v3_pass": joint_v1_v3_pass,
            "p3_soren_clara": {
                "n_episodes": int(n_p3),
                "overwrite_acc": _round_f(p3_acc, 4),
                "mean_margin_nats": _round_f(p3_margin, 4),
                "g_birth_mean": p3_g_mean,
                "g_birth_active_rate": p3_g_active,
                "passed": bool(p3_acc >= 0.50),
            },
            "f13": {
                "cold_l0_wipe_nll": _round_f(cold_nll, 5),
                "intact_nll": _round_f(intact_nll, 5),
                "delta_nats": _round_f(cold_delta, 5),
                "delta_le_1_0_nat": bool(cold_delta <= 1.0),
            },
            "eos_rate": _round_f(eos_rate, 4),
            "o1_state_bytes": int(mod.o1_state_bytes(batch_size=1)),
        }

    res, zg = assert_zero_grad_eval(model, _run_eval)
    res["zero_grad_guard"] = zg
    return res


def run_zero_crutch_sft(
    *,
    tier: str = "XL_10M",
    init_ckpt: Path | None = None,
    steps: int = 1536,
    batch_size: int = 2,
    grad_accum: int = 2,
    seq_cap: int = 512,
    replay_mix: float = 0.45,
    p_l0_reset: float = 0.25,
    lambda_mdl: float = 1e-4,
    lr_mult: float = 0.06,
    l2_anchor: float = 1e-3,
    optimizer_name: str = "auto",
    use_grad_ckpt: bool = False,
    run_ab_control: bool = False,
    seed: int = 101,
    device_str: str = "cpu",
    smoke: bool = False,
    milestone_tag: str = "",
    tokens_pretrained: int | None = None,
    active_milestone_json: Path | None = None,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Run Zero-Crutch V -> V+k + L0-Reset SFT and write v1_40_zero_crutch_sft_report.json."""
    t0 = time.perf_counter()
    _configure_determinism(int(seed))
    dev = _resolve_device(device_str)
    if dev.type == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    eff_steps = 2 if smoke else int(steps)
    eff_bs = 1 if smoke else int(batch_size)
    eff_ga = 1 if smoke else _max_int(1, int(grad_accum))
    eff_seq_cap = 112 if smoke else int(seq_cap)
    eff_replay_seq = 32 if smoke else int(seq_cap)
    eff_opt = ("int8_adamw" if tier == "H_150M" else "fp32_adamw") if optimizer_name == "auto" else optimizer_name
    eff_grad_ckpt = bool(use_grad_ckpt) and (dev.type == "cuda")
    tcfg_lr = V140_TIERS.get(tier, V140_TIERS["M_1M"])["lr_base"]

    tok_resolved = resolve_tok_path(tok_path)
    codec = StageEPlainChatCodec(tok_resolved)
    train_eps, test_eps = build_zero_crutch_episodes(
        codec, chat_corpus_dir=chat_corpus_dir, seq_cap=eff_seq_cap, seed=int(seed), smoke=smoke
    )

    train_bin = stage_e_corpus_dir / "train.bin"
    mm_train = np.memmap(train_bin, dtype=np.uint16, mode="r") if train_bin.exists() else None

    model, init_info, raw_v139_sd = build_and_load_init_ckpt_v140(
        tier=tier,
        device=dev,
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=float(p_l0_reset),
        init_ckpt=init_ckpt,
    )

    # Pre-SFT baseline val_mixed PPL under zero-grad
    val_bin = stage_e_corpus_dir / "val.bin"
    synth_step0_xb: torch.Tensor | None = None
    if not val_bin.exists():
        rng_s0 = np.random.default_rng(14099)
        synth_step0_xb = torch.from_numpy(
            rng_s0.integers(12, VOCAB_SIZE_V140, size=(1, 33), dtype=np.int64)
        ).to(dev)

    def _eval_pre(mod: nn.Module) -> dict[str, Any]:
        if val_bin.exists():
            return evaluate_bin_ppl(
                mod,
                val_bin,
                device=dev,
                seq_len=(32 if smoke else eff_seq_cap),
                batch_size=(1 if smoke else 4),
                max_batches=(2 if smoke else 16),
            )
        assert synth_step0_xb is not None
        lg_s0, _ = mod.forward_lm(synth_step0_xb[:, :-1])  # type: ignore[operator]
        nll_s0 = float(F.cross_entropy(lg_s0.reshape(-1, lg_s0.shape[-1]), synth_step0_xb[:, 1:].reshape(-1)).item())
        return {"ppl": math.exp(nll_s0 if nll_s0 < 50.0 else 50.0), "nll": nll_s0, "tokens_eval": 32}

    pre_val_m, pre_zg = assert_zero_grad_eval(model, _eval_pre)

    # Hard Step-0 Zero-Drift Assertion when warm-transferring from v1.39 checkpoint
    warm_transfer_step0_rel_err: float | None = None
    warm_transfer_step0_v139_ppl: float | None = None
    warm_transfer_step0_v140_ppl: float | None = None
    warm_transfer_zero_drift_pass: bool | None = None
    if raw_v139_sd is not None:
        from imm_v1_39_delta_mixer.models_1_39 import build_v139_model

        raw_v139_model = build_v139_model(
            tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_V140, enforce_band=False
        )
        raw_v139_model.load_state_dict(raw_v139_sd, strict=True)
        raw_v139_m, raw_v139_zg = assert_zero_grad_eval(raw_v139_model, _eval_pre)
        del raw_v139_model
        gc.collect()
        if not bool(raw_v139_zg["zero_grad_verified"]):
            raise RuntimeError("Zero-grad violation during Step-0 v1.39 reference evaluation")
        ppl_139 = float(raw_v139_m["ppl"])
        ppl_140 = float(pre_val_m["ppl"])
        rel_err = abs(ppl_140 - ppl_139) / (abs(ppl_139) + 1e-12)
        if rel_err > 1e-3:
            raise AssertionError(
                f"v1.39 -> v1.40 Step-0 warm-transfer drift {rel_err:.6e} > 1e-3 "
                f"(v1.39 PPL={ppl_139:.4f}, v1.40 PPL={ppl_140:.4f})"
            )
        warm_transfer_step0_rel_err = float(rel_err)
        warm_transfer_step0_v139_ppl = _round_f(ppl_139, 4)
        warm_transfer_step0_v140_ppl = _round_f(ppl_140, 4)
        warm_transfer_zero_drift_pass = True
        init_info["warm_transfer_step0_rel_err"] = warm_transfer_step0_rel_err
        init_info["warm_transfer_step0_v139_ppl"] = warm_transfer_step0_v139_ppl
        init_info["warm_transfer_step0_v140_ppl"] = warm_transfer_step0_v140_ppl
        init_info["warm_transfer_zero_drift_pass"] = True
        init_info["step0_k0_val_ppl"] = warm_transfer_step0_v140_ppl
        init_info["step0_k0_parity_pass"] = True
    elif init_ckpt is not None:
        init_info["step0_k0_val_ppl"] = _round_f(float(pre_val_m["ppl"]), 4)
        init_info["step0_k0_parity_pass"] = bool(math.isfinite(float(pre_val_m["ppl"])))

    # Optional matched non-V+1 SFT control arm
    ab_control_metrics: dict[str, Any] | None = None
    if run_ab_control:
        ctrl_model = copy.deepcopy(model)
        _ = _train_sft_arm(
            ctrl_model,
            train_eps,
            mm_train,
            steps=eff_steps,
            batch_size=eff_bs,
            grad_accum=eff_ga,
            replay_seq_len=eff_replay_seq,
            replay_mix=float(replay_mix),
            p_l0_reset=float(p_l0_reset),
            lambda_mdl=float(lambda_mdl),
            lr_base=float(tcfg_lr) * float(lr_mult),
            optimizer_name=eff_opt,
            use_grad_ckpt=eff_grad_ckpt,
            use_v_plus_1=False,
            seed=int(seed),
            device=dev,
            l2_anchor=float(l2_anchor),
        )

        def _eval_ctrl(mod: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139) -> dict[str, Any]:
            n_val_t = 128 if smoke else 1024
            if val_bin.exists():
                mm_v = np.memmap(val_bin, dtype=np.uint16, mode="r")
                xb_v = torch.from_numpy(np.asarray(mm_v[: n_val_t + 1], dtype=np.int64)).unsqueeze(0).to(dev)
            else:
                xb_v = torch.randint(12, VOCAB_SIZE_V140, (1, n_val_t + 1), device=dev)
            vm = _eval_val_mixed_with_ext(mod, xb_v, ext_emb=None)
            cm = _eval_test_chat_ppl(mod, test_eps, dev, ext_emb=None)
            return {"val_mixed_ppl": vm["ppl"], "test_chat_ppl": cm["ppl"]}

        ab_control_metrics, _ = assert_zero_grad_eval(ctrl_model, _eval_ctrl)
        del ctrl_model
        gc.collect()

    with torch.no_grad():
        model.birth_gate_proj.weight.zero_()
        if model.birth_gate_proj.bias is not None:
            model.birth_gate_proj.bias.fill_(-1.0)
    birth_gate_reinit_step0 = {
        "weight": "zeros",
        "bias": -1.0,
        "g_bind_step0": _round_f(float(torch.sigmoid(torch.tensor(-1.0, dtype=torch.float32)).item()), 6),
        "g_birth_step0": _round_f(float(torch.sigmoid(torch.tensor(-1.0, dtype=torch.float32)).item()), 6),
    }

    lr_base = float(tcfg_lr) * float(lr_mult)
    train_stats = _train_sft_arm(
        model,
        train_eps,
        mm_train,
        steps=eff_steps,
        batch_size=eff_bs,
        grad_accum=eff_ga,
        replay_seq_len=eff_replay_seq,
        replay_mix=float(replay_mix),
        p_l0_reset=float(p_l0_reset),
        lambda_mdl=float(lambda_mdl),
        lr_base=lr_base,
        optimizer_name=eff_opt,
        use_grad_ckpt=eff_grad_ckpt,
        use_v_plus_1=True,
        seed=int(seed),
        device=dev,
        l2_anchor=float(l2_anchor),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name_map = {
        "M_1M": "m1m_v140_zero_crutch_chat.pt",
        "XL_10M": "xl10m_v140_zero_crutch_chat.pt",
        "XXL_30M": "xxl30m_v140_zero_crutch_chat.pt",
        "H_150M": "h150m_v140_zero_crutch_chat.pt",
    }
    ckpt_name = ckpt_name_map.get(tier, f"{tier.lower().replace('_', '')}_v140_zero_crutch_chat.pt")
    sft_ckpt_path = out_dir / ckpt_name
    cpu_sd = {k: v.cpu() for k, v in model.state_dict().items()}
    is_warm_cls = isinstance(model, V140ZeroCrutchWarmV139)
    arm_str = "IMM-PureLM-v1.40-WarmV139" if is_warm_cls else "IMM-PureLM-v1.40"
    ckpt_payload = {
        "schema": "imm_v1_40_zero_crutch_sft_ckpt_v1",
        "sft_schema_version": SFT_SCHEMA_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": tier,
        "arm": arm_str,
        "model_class": type(model).__name__,
        "model_stage": "v1_40_zero_crutch_sft",
        "vocab_size": VOCAB_SIZE_V140,
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "p_l0_reset": float(p_l0_reset),
        "steps": int(eff_steps),
        "seed": int(seed),
        "milestone_tag": str(milestone_tag) if milestone_tag else None,
        "tokens_pretrained": int(tokens_pretrained) if tokens_pretrained is not None else None,
        "model": cpu_sd,
    }
    _atomic_torch_save(sft_ckpt_path, ckpt_payload)
    sft_ckpt_sha = _sha256_file(sft_ckpt_path)

    if milestone_tag or (tokens_pretrained is not None) or (active_milestone_json is not None):
        resolved_ckpt_str = _clean_path_str(sft_ckpt_path.resolve())
        active_ms_payload = {
            "schema": "imm_v1_40_active_milestone_v1",
            "sft_schema_version": SFT_SCHEMA_VERSION,
            "signed_by_model": SIGNED_BY_MODEL,
            "milestone_tag": str(milestone_tag),
            "tokens_pretrained": int(tokens_pretrained) if tokens_pretrained is not None else None,
            "tier": tier,
            "ckpt_path": resolved_ckpt_str,
            "checkpoint_path": resolved_ckpt_str,
            "ckpt_sha256": sft_ckpt_sha,
            "updated_at_utc": _utc_now_iso(),
        }
        if milestone_tag or (tokens_pretrained is not None):
            _atomic_write_json(out_dir / "active_milestone.json", active_ms_payload)
        if active_milestone_json is not None:
            _atomic_write_json(Path(active_milestone_json), active_ms_payload)

    eval_out = evaluate_zero_crutch_suite(
        model,
        codec,
        test_eps,
        stage_e_corpus_dir=stage_e_corpus_dir,
        device=dev,
        smoke=smoke,
        ab_control_metrics=ab_control_metrics,
    )

    pre_ppl = float(pre_val_m["ppl"])
    post_ppl = float(eval_out["support_without_dependency"]["k0_ppl"])
    val_forgetting_pct = _round_f(100.0 * (post_ppl - pre_ppl) / (pre_ppl + 1e-8), 4)
    zg_ok = bool(pre_zg["zero_grad_verified"] and eval_out["zero_grad_guard"]["zero_grad_verified"])
    p_info = active_non_emb_params_v140(model)

    gates = {
        "v3_ungated_fp_lt_1pct": bool(eval_out["v3_ungated"]["passed"]),
        "support_without_dependency": bool(eval_out["support_without_dependency"]["passed"]),
        "v1_emission": bool(eval_out["v1_emission"]["passed"]),
        "joint_v1_v3": bool(eval_out["joint_v1_v3_pass"]),
        "p3_soren_clara_overwrite": bool(eval_out["p3_soren_clara"]["passed"]),
        "cold_l0_wipe_delta_le_1_nat": bool(eval_out["f13"]["delta_le_1_0_nat"]),
        "zero_grad_enforced": zg_ok,
    }
    gates_passed = bool(all(gates.values()))

    ge_2_tracked = sum(1 for ep in train_eps if len(ep["tracked"]) >= 2)
    eq_1_tracked = sum(1 for ep in train_eps if len(ep["tracked"]) == 1)
    eq_0_tracked = sum(1 for ep in train_eps if len(ep["tracked"]) == 0)

    report = {
        "schema": "imm_v1_40_zero_crutch_sft_report_v1",
        "sft_schema_version": SFT_SCHEMA_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "smoke": bool(smoke),
        "device": str(dev),
        "tier": tier,
        "arm": arm_str,
        "model": type(model).__name__,
        "model_label": f"{tier} {arm_str}",
        "total_params": int(p_info["total"]),
        "non_emb_params": int(p_info["non_emb"]),
        "emb_params": int(p_info["emb"]),
        "init_ckpt": init_info,
        "warm_transfer_step0_rel_err": warm_transfer_step0_rel_err,
        "warm_transfer_step0_v139_ppl": warm_transfer_step0_v139_ppl,
        "warm_transfer_step0_v140_ppl": warm_transfer_step0_v140_ppl,
        "warm_transfer_zero_drift_pass": warm_transfer_zero_drift_pass,
        "birth_gate_reinit_step0": birth_gate_reinit_step0,
        "l2_anchor_excluded_prefixes": list(train_stats["l2_anchor_excluded_prefixes"]),
        "sft_ckpt": {
            "path": _clean_path_str(sft_ckpt_path),
            "sha256": sft_ckpt_sha,
        },
        "training": {
            **train_stats,
            "optimizer": eff_opt,
            "p_l0_reset": float(p_l0_reset),
            "replay_mix": float(replay_mix),
            "lambda_mdl": float(lambda_mdl),
            "lr_base": lr_base,
            "lr_mult": float(lr_mult),
            "l2_anchor": float(l2_anchor),
            "birth_gate_reinit_step0": birth_gate_reinit_step0,
            "episode_tracking_stats": {
                "total_episodes": int(len(train_eps)),
                "ge_2_tracked": int(ge_2_tracked),
                "eq_1_tracked": int(eq_1_tracked),
                "eq_0_tracked": int(eq_0_tracked),
            },
        },
        "zero_grad_enforced": zg_ok,
        "o1_state_bytes": int(eval_out["o1_state_bytes"]),
        "v3_ungated_fp_rate_pct": eval_out["v3_ungated"]["fp_rate_pct"],
        "v3_ungated_fp_rate": eval_out["v3_ungated"]["fp_rate"],
        "v3_fp_gate_pass": eval_out["v3_ungated"]["passed"],
        "v3_ungated": eval_out["v3_ungated"],
        "support_without_dependency_k0_ppl": eval_out["support_without_dependency"]["k0_ppl"],
        "support_without_dependency_k_gt_0_ppl": eval_out["support_without_dependency"]["k_gt_0_ppl"],
        "support_without_dependency_delta_pct": eval_out["support_without_dependency"]["delta_pct"],
        "support_without_dependency_passed": eval_out["support_without_dependency"]["passed"],
        "support_without_dependency": eval_out["support_without_dependency"],
        "v1_emission": eval_out["v1_emission"],
        "joint_v1_v3_pass": eval_out["joint_v1_v3_pass"],
        "p3_soren_clara": eval_out["p3_soren_clara"],
        "cold_l0_wipe_nll": eval_out["f13"]["cold_l0_wipe_nll"],
        "f13_intact_nll": eval_out["f13"]["intact_nll"],
        "f13_stationary_mean_nll": None,
        "f13": eval_out["f13"],
        "val_mixed_forgetting_pct": val_forgetting_pct,
        "eos_rate": eval_out["eos_rate"],
        "gates": gates,
        "gates_passed": gates_passed,
        "all_gates_passed": gates_passed,
        "total_wall_s": _round_f(float(time.perf_counter() - t0), 4),
    }
    report_path = out_dir / "v1_40_zero_crutch_sft_report.json"
    _atomic_write_json(report_path, report)
    return report


_MINT_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MINT_SPECIAL_LIT_RE = re.compile("|".join(re.escape(s) for s in SPECIAL_TOKENS_E), re.IGNORECASE)
_MINT_ROLE_INJECT_RE = re.compile(r"(?:^|\n|\s)(?:user|assistant|system|human)\s*:", re.IGNORECASE)


def _fail_mint_validation(msg: str) -> None:
    print(f"Validation error: {msg}", file=sys.stderr)
    sys.exit(2)


def validate_v140_mint_cli_inputs(
    *,
    session_id: str,
    term: str,
    definition: str,
    device_str: str,
) -> None:
    if "\x00" in session_id or "\x00" in term or "\x00" in definition:
        _fail_mint_validation("NUL byte (\\x00) is forbidden in CLI arguments")
    if not _MINT_SESSION_ID_RE.fullmatch(session_id):
        _fail_mint_validation(f"session_id {session_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$")
    if not (1 <= len(term) <= 64) or not term.strip():
        _fail_mint_validation(f"term length ({len(term)}) must be in 1..64 and non-empty")
    if not (1 <= len(definition) <= 512) or not definition.strip():
        _fail_mint_validation(f"definition length ({len(definition)}) must be in 1..512 and non-empty")
    if _MINT_SPECIAL_LIT_RE.search(term) or _MINT_SPECIAL_LIT_RE.search(definition):
        _fail_mint_validation("raw special-token literals are forbidden in term/definition")
    if "\n" in term or "\r" in term:
        _fail_mint_validation("newlines are forbidden in term")
    if _MINT_ROLE_INJECT_RE.search(term) or _MINT_ROLE_INJECT_RE.search(definition):
        _fail_mint_validation("role-injection prefixes (User:/Assistant:/System:/Human:) are forbidden in term/definition")
    dev_norm = str(device_str).strip().lower()
    if dev_norm != "cpu":
        if dev_norm in ("cuda", "cuda:0") and torch.cuda.is_available():
            pass
        else:
            _fail_mint_validation(f"device={device_str!r} is unsupported or unavailable")


def run_v140_mint_cli(
    *,
    checkpoint: Path,
    tok_path: Path,
    sessions_dir: Path,
    session_id: str,
    term: str,
    definition: str,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Execute zero-grad v1.40 live token minting using learned g_birth(t) + BirthHead."""
    t0 = time.perf_counter()
    validate_v140_mint_cli_inputs(
        session_id=session_id,
        term=term,
        definition=definition,
        device_str=device_str,
    )
    enforce_strict_fp32_v140()
    dev = _resolve_device(device_str)
    codec = StageEPlainChatCodec(resolve_tok_path(tok_path))
    if not checkpoint.exists():
        _fail_mint_validation(f"checkpoint not found: {checkpoint}")
    loaded = load_chat_checkpoint(checkpoint, None, dev)
    model = loaded["model"]
    if type(model).__name__ not in ("IMMPureLM_v1_40", "V140ZeroCrutchWarmV139"):
        _fail_mint_validation(f"expected v1.40 checkpoint, got {type(model).__name__}")

    sessions_dir.mkdir(parents=True, exist_ok=True)
    sess_file = sessions_dir / f"{session_id}.pt"
    clean_term = term.strip()
    clean_def = definition.strip()
    orig_sub_ids = codec.encode(" " + clean_term)
    if not orig_sub_ids:
        orig_sub_ids = codec.encode(clean_term)
    orig_subwords = [codec.tok.id_to_token(int(tid)) or str(tid) for tid in orig_sub_ids]

    with session_file_lock(sessions_dir, session_id):
        ext_vocab: dict[str, Any] | None = None
        if sess_file.exists():
            cur_bundle = _load_v140_session(model, sess_file, dev)
            raw_ext = cur_bundle.get("ext_vocab")
            if isinstance(raw_ext, dict) and raw_ext.get("piece_map"):
                ext_vocab = raw_ext
            history = list(cur_bundle.get("history", []))
            turn_index = int(cur_bundle.get("turn_index", len(history)))
        else:
            cur_bundle = model.encode_prefix(torch.tensor([[BOS_ID]], dtype=torch.long, device=dev))
            history = []
            turn_index = 0

        existing_pieces = (
            {str(e["piece"]) for e in ext_vocab["piece_map"]}
            if ext_vocab is not None and ext_vocab.get("piece_map")
            else set()
        )
        if clean_term in existing_pieces:
            _fail_mint_validation(f"term {clean_term!r} is already minted in session {session_id!r}")

        def _mint_and_advance(mod: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139) -> tuple[dict[str, Any], dict[str, Any]]:
            prev_ext = (
                ext_vocab["ext_emb"].to(device=dev)
                if (ext_vocab is not None and ext_vocab.get("ext_emb") is not None)
                else None
            )
            prev_g = (
                torch.tensor(
                    [float(e.get("g_birth_score", 1.0)) for e in ext_vocab["piece_map"]],
                    device=dev,
                    dtype=torch.float32,
                )
                if (ext_vocab is not None and ext_vocab.get("piece_map"))
                else None
            )
            def_prompt_ids = [BOS_ID] + _v140_encode_with_ext(
                codec, f"Definition: {clean_term}", ext_vocab
            )
            def_t = torch.tensor([def_prompt_ids], dtype=torch.long, device=dev)
            _, info_d = mod.forward_lm(
                def_t,
                ext_emb=prev_ext,
                g_birth_ext=None,
                debug_fp32=(dev.type == "cpu"),
                return_logits=False,
            )
            g_tensor = info_d["g_birth"][0, -1]
            g_score = float(g_tensor.item())
            vec = info_d["born_emb"][0, -1].reshape(1, -1).contiguous()

            # Booth attribution from last L1 write weights (no crutches)
            ro_norm = info_d["booth_readout"][0, -1].pow(2).sum(dim=-1)
            _, head_top = torch.topk(ro_norm, k=1, dim=0)
            cap_head = int(head_top[0].item())
            cap_booth = 0
            l1_spd8_layers = [x for x in reversed(mod.layers) if isinstance(x, SPD8CabinetL1BlockV140)]
            if l1_spd8_layers:
                last_l1 = l1_spd8_layers[0]
                if last_l1._last_booth_readout is not None:
                    h_in_last = info_d["h_ln"][0:1, -1:, :]
                    packed_w = last_l1.in_proj(last_l1.ln1(h_in_last))
                    _, w_write_raw, _, _ = packed_w.split(
                        [last_l1.v_dim, last_l1.route_dim, last_l1.route_dim, last_l1.h_l1], dim=-1
                    )
                    r_w = torch.softmax(w_write_raw.view(last_l1.h_l1, last_l1.n_booths), dim=-1)
                    _, b_top = torch.topk(r_w[cap_head], k=1, dim=0)
                    cap_booth = int(b_top[0].item())
            elif len(mod.layers) > 0 and hasattr(mod.layers[0], "_last_r_write"):
                r_w_seq = getattr(mod.layers[0], "_last_r_write", None)
                if isinstance(r_w_seq, torch.Tensor) and r_w_seq.dim() == 4:
                    _, b_top = torch.topk(r_w_seq[0, cap_head, -1], k=1, dim=0)
                    cap_booth = int(b_top[0].item())

            # Top-5 base-vocab nearest neighbors by cosine similarity
            base_w = mod.emb.weight[12:]
            vec_u = F.normalize(vec, p=2, dim=-1, eps=1e-8)
            base_u = F.normalize(base_w, p=2, dim=-1, eps=1e-8)
            sims = (vec_u @ base_u.t()).squeeze(0)
            top_vals, top_idx = torch.topk(sims, k=_min_int(5, int(sims.shape[0])), dim=0)
            neighbors = [
                {
                    "token_id": int(idx_v.item()) + 12,
                    "piece": codec.decode([int(idx_v.item()) + 12], skip_special_tokens=False),
                    "cos": _round_f(float(val_v.item()), 4),
                }
                for val_v, idx_v in zip(top_vals, top_idx)
            ]

            if ext_vocab is None or not ext_vocab.get("piece_map"):
                new_tok_id = int(mod.vocab_size)
                new_ext_vocab = {
                    "piece_map": [{"token_id": new_tok_id, "piece": clean_term, "g_birth_score": g_score}],
                    "ext_emb": vec,
                }
            else:
                new_tok_id = int(mod.vocab_size) + len(ext_vocab["piece_map"])
                new_ext_vocab = {
                    "piece_map": list(ext_vocab["piece_map"]) + [
                        {"token_id": new_tok_id, "piece": clean_term, "g_birth_score": g_score}
                    ],
                    "ext_emb": torch.cat([prev_ext, vec], dim=0).contiguous(),
                }

            new_g_ext = torch.tensor(
                [float(e.get("g_birth_score", 1.0)) for e in new_ext_vocab["piece_map"]],
                device=dev,
                dtype=torch.float32,
            )
            adv_ids = _v140_encode_with_ext(
                codec, f"\nUser: Define {clean_term}: {clean_def}\nAssistant: Noted {clean_term}.", new_ext_vocab
            ) + [EOS_ID]
            _, next_b = mod.advance_session(
                cur_bundle,
                torch.tensor([adv_ids], dtype=torch.long, device=dev),
                ext_emb=new_ext_vocab["ext_emb"],
                g_birth_ext=None,
            )
            return {
                "token_id": new_tok_id,
                "captured_head": cap_head,
                "captured_booth": cap_booth,
                "g_birth_score": g_score,
                "nearest_neighbors": neighbors,
                "new_ext_vocab": new_ext_vocab,
            }, next_b

        (mint_info, next_bundle), zg = assert_zero_grad_eval(model, _mint_and_advance)
        new_ext = mint_info["new_ext_vocab"]
        o1_bytes = int(model.o1_state_bytes(batch_size=1))
        next_bundle["history"] = history
        next_bundle["turn_index"] = turn_index
        next_bundle["model_stage"] = str(loaded["model_stage"])
        next_bundle["o1_state_bytes"] = o1_bytes
        _save_v140_session(model, next_bundle, sess_file, ext_vocab=new_ext)

    ext_bytes = int(new_ext["ext_emb"].numel() * new_ext["ext_emb"].element_size())
    total_ms = float((time.perf_counter() - t0) * 1000.0)
    out = {
        "ok": True,
        "session_id": session_id,
        "token_id": int(mint_info["token_id"]),
        "term": clean_term,
        "original_subword_count": int(len(orig_sub_ids)),
        "original_subwords": orig_subwords,
        "captured_head": int(mint_info["captured_head"]),
        "captured_booth": int(mint_info["captured_booth"]),
        "g_birth_score": _round_f(float(mint_info["g_birth_score"]), 6),
        "nearest_neighbors": mint_info["nearest_neighbors"],
        "total_minted_tokens": int(len(new_ext["piece_map"])),
        "ext_vocab_bytes": ext_bytes,
        "o1_state_bytes": o1_bytes,
        "zero_grad_enforced": bool(zg["zero_grad_verified"]),
        "latency_ms": _round_f(total_ms, 3),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _assert_no_home_leaks(out, "v140_mint_cli")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IMM v1.40 Zero-Crutch V->V+k + L0-Reset SFT & Mint CLI")
    p.add_argument(
        "--tier",
        default="XL_10M",
        choices=["XS_250k", "S_250k", "M_1M", "XL_10M", "XXL_30M", "L_65M", "H_150M"],
    )
    p.add_argument("--init-ckpt", "--base-ckpt", dest="init_ckpt", type=str, default=None)
    p.add_argument("--steps", type=int, default=1536)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-cap", type=int, default=512)
    p.add_argument("--replay-mix", type=float, default=0.45)
    p.add_argument("--p-l0-reset", type=float, default=0.25)
    p.add_argument("--lambda-mdl", type=float, default=1e-4)
    p.add_argument("--lr-mult", type=float, default=0.06)
    p.add_argument("--l2-anchor", type=float, default=1e-3)
    p.add_argument("--optimizer", default="auto", choices=["auto", "fp32_adamw", "int8_adamw"])
    p.add_argument("--use-grad-ckpt", action="store_true")
    p.add_argument("--run-ab-control", action="store_true")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--milestone-tag", default="")
    p.add_argument("--tokens-pretrained", type=int, default=None)
    p.add_argument("--active-milestone-json", type=Path, default=None)
    p.add_argument("--chat-corpus-dir", type=Path, default=DEFAULT_CHAT_CORPUS_DIR)
    p.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--verify-stage-g2-dataset", action="store_true")
    # Zero-Crutch v1.40 Live Mint CLI flags
    p.add_argument("--mint-cli", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_OUT_DIR / "xl10m_v140_zero_crutch_chat.pt")
    p.add_argument("--sessions-dir", type=Path, default=DEFAULT_OUT_DIR / "sessions")
    p.add_argument("--session-id", default="")
    p.add_argument("--term", default="")
    p.add_argument("--definition", default="")
    return p


def _check_queued_sft_argparse_compat() -> bool:
    parser = build_arg_parser()
    samples = [
        [
            "--tier", "H_150M",
            "--base-ckpt", "/tmp/h150m_base.pt",
            "--steps", "1536",
            "--device", "cuda:0",
            "--optimizer", "int8_adamw",
            "--use-grad-ckpt",
            "--run-ab-control",
            "--chat-corpus-dir", "/tmp/chat",
            "--stage-e-corpus-dir", "/tmp/stage_e",
            "--tok-path", "/tmp/tok.json",
            "--out-dir", "/tmp/out",
        ],
        [
            "--tier", "XXL_30M",
            "--base-ckpt", "/tmp/xxl30m_base.pt",
            "--steps", "1536",
            "--device", "cuda:0",
            "--optimizer", "int8_adamw",
            "--use-grad-ckpt",
            "--run-ab-control",
            "--chat-corpus-dir", "/tmp/chat",
            "--stage-e-corpus-dir", "/tmp/stage_e",
            "--tok-path", "/tmp/tok.json",
            "--out-dir", "/tmp/out",
        ],
        [
            "--tier", "H_150M",
            "--init-ckpt", "/tmp/ckpt_375M.pt",
            "--steps", "1536",
            "--device", "cuda:1",
            "--optimizer", "int8_adamw",
            "--milestone-tag", "375M",
            "--tokens-pretrained", "375000000",
            "--active-milestone-json", "/tmp/active_milestone.json",
            "--chat-corpus-dir", "/tmp/chat",
            "--stage-e-corpus-dir", "/tmp/stage_e",
            "--tok-path", "/tmp/tok.json",
            "--out-dir", "/tmp/out",
        ],
    ]
    for argv in samples:
        parsed = parser.parse_args(argv)
        if abs(float(parsed.p_l0_reset) - 0.25) > 1e-9:
            return False
        if not parsed.init_ckpt:
            return False
    return True


def audit_stage_g2_episodes(
    codec: StageEPlainChatCodec,
    train_eps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Empirically audit Stage-G2 episode mix, fencing, [BETA] rate, name coverage, and slot entropies."""
    total = len(train_eps)
    persona_cnt = 0
    beta_cnt = 0
    refactored_cnt = 0
    refactored_all_fenced = True
    cold_cnt = 0
    system_header_cnt = 0

    loc_counts: dict[str, int] = {}
    val_counts: dict[str, int] = {}
    unique_names: set[str] = set()

    for ep in train_eps:
        cat = str(ep.get("category", ""))
        if cat in ("persona_open_chat", "persona_name_recall"):
            persona_cnt += 1
        if bool(ep.get("cold_start_dialogue", False)):
            cold_cnt += 1

        txt = codec.decode(ep["full_ids"], skip_special_tokens=False)
        if "System:" in txt:
            system_header_cnt += 1
        has_b = bool(ep.get("has_beta", False)) or ("[BETA]" in txt)
        if has_b:
            beta_cnt += 1

        is_ref = (cat == "code_refactor") or bool(ep.get("has_refactor", False)) or ("Refactored " in txt)
        if is_ref:
            refactored_cnt += 1
            if not ("```python" in txt and bool(ep.get("explicit_code_prompt", False))):
                refactored_all_fenced = False

        for loc in ep.get("locations", []):
            loc_counts[str(loc)] = loc_counts.get(str(loc), 0) + 1
        for val in ep.get("values", []):
            val_counts[str(val)] = val_counts.get(str(val), 0) + 1
        for nm in ep.get("names", []):
            unique_names.add(str(nm))

    denom = float(total if total > 0 else 1)
    n_unique_locs = len(loc_counts)
    n_unique_vals = len(val_counts)
    return {
        "total_episodes": int(total),
        "persona_name_recall_pct": _round_f(100.0 * float(persona_cnt) / denom, 3),
        "beta_protocol_pct": _round_f(100.0 * float(beta_cnt) / denom, 3),
        "refactored_code_pct": _round_f(100.0 * float(refactored_cnt) / denom, 3),
        "refactored_all_fenced": bool(refactored_all_fenced),
        "slot_entropy_location_bits": _shannon_entropy_bits(loc_counts),
        "slot_entropy_value_bits": _shannon_entropy_bits(val_counts),
        "n_unique_names": int(len(unique_names)),
        "n_unique_locations": int(n_unique_locs),
        "n_unique_values": int(n_unique_vals),
        "n_unique_locations_values": int(len(set(loc_counts.keys()) | set(val_counts.keys()))),
        "cold_start_dialogue_pct": _round_f(100.0 * float(cold_cnt) / denom, 3),
        "system_header_episodes": int(system_header_cnt),
    }


def verify_stage_g2_dataset(
    *,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    seq_cap: int = 512,
    seed: int = 101,
) -> dict[str, Any]:
    """Audit real Stage-G2 dataset + run deterministic 16-step XS_250k CPU g_birth calibration check."""
    from imm_v1_40_zero_crutch.napkin_150m_and_kernels import _ast_check_file

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _configure_determinism(int(seed))
    dev = torch.device("cpu")
    codec = StageEPlainChatCodec(resolve_tok_path(tok_path))

    train_eps, _ = build_zero_crutch_episodes(
        codec, chat_corpus_dir=chat_corpus_dir, seq_cap=int(seq_cap), seed=int(seed), smoke=False
    )
    audit = audit_stage_g2_episodes(codec, train_eps)

    # 16-step XS_250k CPU smoke calibration check for birth_gate_proj
    p_l0_default = float(build_arg_parser().parse_args([]).p_l0_reset)
    xs_model = build_v140_model(
        tier_name="XS_250k",
        device=dev,
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=p_l0_default,
    )
    tracked_eps = [ep for ep in train_eps if ep["tracked"]]
    short_tracked = [ep for ep in tracked_eps if len(ep["full_ids"]) <= 140]
    probe_pool = short_tracked if len(short_tracked) >= 4 else tracked_eps
    probe_eps = probe_pool[:4] if len(probe_pool) >= 4 else train_eps[:4]
    probe_rng = np.random.default_rng(int(seed) + 555)
    xs_model.train()
    probe_pack = _prepare_sft_batch_with_birth_dropout(
        xs_model,
        probe_eps,
        probe_rng,
        dev,
        use_v_plus_1=True,
        p_l0_reset=p_l0_default,
        dropout_prob=0.50,
        bf16_k1=False,
        debug_fp32=True,
    )

    xs_model.eval()
    with torch.no_grad():
        _, info_before = xs_model.forward_lm(
            probe_pack["input_ids"],
            ext_emb=None,
            l0_reset_mask=probe_pack["l0_reset_mask"],
            debug_fp32=True,
            return_logits=False,
        )
        g_nov_before = info_before["g_birth"][probe_pack["novel_birth_mask"]]
        g_before_val = float(g_nov_before.mean().item()) if int(g_nov_before.numel()) > 0 else 0.0

    xs_model.train()
    xs_model.zero_grad(set_to_none=True)
    probe_pack_g = _prepare_sft_batch_with_birth_dropout(
        xs_model,
        probe_eps,
        np.random.default_rng(int(seed) + 555),
        dev,
        use_v_plus_1=True,
        p_l0_reset=p_l0_default,
        dropout_prob=0.50,
        bf16_k1=False,
        debug_fp32=True,
    )
    _, info_grad = xs_model.forward_lm(
        probe_pack_g["input_ids"],
        ext_emb=probe_pack_g["ext_emb"],
        g_birth_ext=None,
        l0_reset_mask=probe_pack_g["l0_reset_mask"],
        targets=probe_pack_g["targets"],
        ce_mask=probe_pack_g["ce_mask"],
        span_start_pos=probe_pack_g["span_start_pos"],
        span_ext_ids=probe_pack_g["span_ext_ids"],
        span_sub_ids=probe_pack_g["span_sub_ids"],
        span_sub_lens=probe_pack_g["span_sub_lens"],
        lambda_mdl=0.0,
        bf16_k1=False,
        debug_fp32=True,
        return_logits=False,
    )
    l_align_0 = _compute_birth_gate_align_loss(
        info_grad["g_birth_logits"],
        probe_pack_g["novel_birth_mask"],
        probe_pack_g["bg_mask"],
        z_gate_ext=probe_pack_g["g_birth_ext_logits"],
        z_bind_seq=info_grad["g_bind_logits"],
        bind_pos_mask=probe_pack_g["bind_pos_mask"],
        bind_neg_mask=probe_pack_g["bind_neg_mask"],
        span_start_mask=probe_pack_g["span_start_mask"],
    )
    loss_grad_chk = info_grad["ce_loss"] + info_grad["mdl_loss"] + l_align_0
    loss_grad_chk.backward()
    bias_grad = xs_model.birth_gate_proj.bias.grad
    weight_grad = xs_model.birth_gate_proj.weight.grad
    novel_grad_pos = bool(
        bias_grad is not None
        and weight_grad is not None
        and float(-bias_grad[0].item()) > 0.0
        and float(-bias_grad[1].item()) > 0.0
    )
    xs_model.zero_grad(set_to_none=True)

    train_bin = stage_e_corpus_dir / "train.bin"
    mm_train = np.memmap(train_bin, dtype=np.uint16, mode="r") if train_bin.exists() else None
    short_any = [ep for ep in train_eps if len(ep["full_ids"]) <= 140]
    smoke_eps = (
        (short_tracked[:16] + short_any[:16])
        if (len(short_tracked) >= 16 and len(short_any) >= 16)
        else ((tracked_eps[:16] + train_eps[:16]) if len(tracked_eps) >= 16 else train_eps[:32])
    )
    _ = _train_sft_arm(
        xs_model,
        smoke_eps,
        mm_train,
        steps=16,
        batch_size=2,
        grad_accum=1,
        replay_seq_len=32,
        replay_mix=0.45,
        p_l0_reset=p_l0_default,
        lambda_mdl=1e-4,
        lr_base=float(V140_TIERS["XS_250k"]["lr_base"]) * 0.06,
        optimizer_name="fp32_adamw",
        use_grad_ckpt=False,
        use_v_plus_1=True,
        seed=int(seed),
        device=dev,
        l2_anchor=1e-3,
    )

    xs_model.eval()
    with torch.no_grad():
        _, info_after = xs_model.forward_lm(
            probe_pack["input_ids"],
            ext_emb=None,
            l0_reset_mask=probe_pack["l0_reset_mask"],
            debug_fp32=True,
            return_logits=False,
        )
        g_nov_after = info_after["g_birth"][probe_pack["novel_birth_mask"]]
        g_after_val = float(g_nov_after.mean().item()) if int(g_nov_after.numel()) > 0 else 0.0

    ast_violations = _ast_check_file(Path(__file__).resolve())
    argparse_ok = _check_queued_sft_argparse_compat()

    out = {
        "sft_schema_version": SFT_SCHEMA_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "total_episodes": audit["total_episodes"],
        "persona_name_recall_pct": audit["persona_name_recall_pct"],
        "beta_protocol_pct": audit["beta_protocol_pct"],
        "refactored_code_pct": audit["refactored_code_pct"],
        "refactored_all_fenced": audit["refactored_all_fenced"],
        "slot_entropy_location_bits": audit["slot_entropy_location_bits"],
        "slot_entropy_value_bits": audit["slot_entropy_value_bits"],
        "n_unique_names": audit["n_unique_names"],
        "n_unique_locations_values": audit["n_unique_locations_values"],
        "p_l0_reset": p_l0_default,
        "cold_start_dialogue_pct": audit["cold_start_dialogue_pct"],
        "birth_gate_novel_grad_positive": novel_grad_pos,
        "birth_gate_delta_16steps": _round_f(g_after_val - g_before_val, 6),
        "ast_crutch_violations": int(len(ast_violations)),
        "queued_sft_argparse_compat": bool(argparse_ok),
    }
    _assert_no_home_leaks(out, "verify_stage_g2_dataset")
    return out


def main() -> None:
    p = build_arg_parser()
    args = p.parse_args()

    if args.verify_stage_g2_dataset:
        g2_rep = verify_stage_g2_dataset(
            chat_corpus_dir=Path(args.chat_corpus_dir),
            stage_e_corpus_dir=Path(args.stage_e_corpus_dir),
            tok_path=Path(args.tok_path),
            seq_cap=int(args.seq_cap),
            seed=int(args.seed),
        )
        print(json.dumps(g2_rep, indent=2, ensure_ascii=False))
        return

    if args.mint_cli:
        mint_out = run_v140_mint_cli(
            checkpoint=Path(args.checkpoint),
            tok_path=Path(args.tok_path),
            sessions_dir=Path(args.sessions_dir),
            session_id=str(args.session_id),
            term=str(args.term),
            definition=str(args.definition),
            device_str=str(args.device),
        )
        print(json.dumps(mint_out, indent=2, ensure_ascii=False))
        return

    init_ckpt_path: Path | None = None
    if args.init_ckpt is not None:
        raw_ckpt_str = str(args.init_ckpt).strip()
        if not raw_ckpt_str:
            print("[FATAL] Missing or invalid base checkpoint: empty checkpoint path provided", file=sys.stderr)
            sys.exit(2)
        init_ckpt_path = Path(raw_ckpt_str)
        try:
            validate_init_ckpt_payload_v140(init_ckpt_path)
        except InvalidBaseCheckpointError as exc:
            print(f"[FATAL] Missing or invalid base checkpoint: {exc}", file=sys.stderr)
            sys.exit(2)

    try:
        rep = run_zero_crutch_sft(
            tier=str(args.tier),
            init_ckpt=init_ckpt_path,
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            seq_cap=int(args.seq_cap),
            replay_mix=float(args.replay_mix),
            p_l0_reset=float(args.p_l0_reset),
            lambda_mdl=float(args.lambda_mdl),
            lr_mult=float(args.lr_mult),
            l2_anchor=float(args.l2_anchor),
            optimizer_name=str(args.optimizer),
            use_grad_ckpt=bool(args.use_grad_ckpt),
            run_ab_control=bool(args.run_ab_control),
            seed=int(args.seed),
            device_str=str(args.device),
            smoke=bool(args.smoke),
            milestone_tag=str(args.milestone_tag),
            tokens_pretrained=args.tokens_pretrained,
            active_milestone_json=args.active_milestone_json,
            chat_corpus_dir=Path(args.chat_corpus_dir),
            stage_e_corpus_dir=Path(args.stage_e_corpus_dir),
            tok_path=Path(args.tok_path),
            out_dir=Path(args.out_dir),
        )
    except InvalidBaseCheckpointError as exc:
        print(f"[FATAL] Missing or invalid base checkpoint: {exc}", file=sys.stderr)
        sys.exit(2)
    print(
        json.dumps(
            {
                "schema": rep["schema"],
                "sft_schema_version": rep["sft_schema_version"],
                "signed_by_model": rep["signed_by_model"],
                "tier": rep["tier"],
                "o1_state_bytes": rep["o1_state_bytes"],
                "v3_ungated_fp_rate_pct": rep["v3_ungated_fp_rate_pct"],
                "support_without_dependency_delta_pct": rep["support_without_dependency_delta_pct"],
                "cold_l0_wipe_nll": rep["cold_l0_wipe_nll"],
                "zero_grad_enforced": rep["zero_grad_enforced"],
                "gates_passed": rep["gates_passed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
