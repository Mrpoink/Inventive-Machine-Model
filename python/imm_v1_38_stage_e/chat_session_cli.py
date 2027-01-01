"""Fast CPU Stateful O(1) Multi-Turn Chat CLI for Stage E XL_10M IMM-PureLM."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import uuid

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_36_scaling.models_1_36 import unpack_spd8_upper
from imm_v1_38_precursor.models_1_38 import build_v138_model, enforce_strict_fp32
from imm_v1_38_stage_d.session_persistence import (
    SESSION_ID_RE,
    advance_session_prefix,
    generate_from_session,
    init_session_state,
    load_session,
    save_session,
    session_file_lock,
    wipe_l0_state,
)
from imm_v1_38_stage_e import (
    BOS_ID as E_BOS_ID,
    EOS_ID as E_EOS_ID,
    PAD_ID as E_PAD_ID,
    SIGNED_BY_MODEL,
    SPECIAL_TOKENS_E,
    UNK_ID as E_UNK_ID,
    VOCAB_SIZE_E,
)

try:
    from imm_v1_40_zero_crutch import VOCAB_SIZE_V140
except ImportError:
    VOCAB_SIZE_V140 = VOCAB_SIZE_E

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
IMM_PURELM_CANDIDATE = "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"
DEFAULT_CHAT_SFT_DIR = Path("/data/imm_v1_38_stage_e_chat_sft")
DEFAULT_CKPT_PATH = DEFAULT_CHAT_SFT_DIR / "xl10m_imm_chat_sft.pt"
DEFAULT_FALLBACK_BASE_CKPT = Path(
    "/data/imm_v1_38_stage_e_run/jobs/e1_anchor_XL10M_IMM-PureLM_s101/ckpts/ckpt_latest.pt"
)
DEFAULT_SESSIONS_DIR = DEFAULT_CHAT_SFT_DIR / "sessions"
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
_SPECIAL_LIT_RE = re.compile("|".join(re.escape(s) for s in SPECIAL_TOKENS_E))
_SPECIAL_LIT_CI_RE = re.compile("|".join(re.escape(s) for s in SPECIAL_TOKENS_E), re.IGNORECASE)
_ROLE_INJECT_RE = re.compile(r"(?:^|\n|\s)(?:user|assistant|system|human)\s*:", re.IGNORECASE)
LEGACY_STAGE_D_SYSTEM_HEADER = (
    "System: You are a helpful, concise assistant. Answer the user directly and accurately.\n"
)


def detect_sft_schema_version(raw_ckpt: dict[str, Any], is_v140: bool) -> str:
    """Detect SFT turn-framing schema version from checkpoint metadata."""
    raw_ver = raw_ckpt.get("sft_schema_version")
    if isinstance(raw_ver, str) and raw_ver.strip():
        return raw_ver.strip()
    if is_v140:
        return "v1_40_stage_d_legacy"
    return "v1_38_stage_e"


def resolve_tok_path(tok_path: Path | str) -> Path:
    p = Path(tok_path)
    if p.is_absolute() or p.exists():
        return p
    cand = REPO_ROOT / p
    return cand if cand.exists() else p


def sanitize_special_tokens(text: str) -> str:
    """Neutralize raw special-token literals (e.g. <EOS> -> [EOS]) so user text cannot inject control IDs."""
    if not text:
        return ""
    return _SPECIAL_LIT_RE.sub(lambda m: f"[{m.group(0)[1:-1]}]", text)


class StageEPlainChatCodec:
    """Lossless 16,384-BPE plain-turn chat codec (User: ...\\nAssistant: ...<EOS>)."""

    def __init__(self, tok_path: Path | str = DEFAULT_TOK_PATH) -> None:
        self.tok_path = resolve_tok_path(tok_path)
        if not self.tok_path.exists():
            raise FileNotFoundError(f"Stage-E 16K tokenizer missing: {self.tok_path}")
        self.tok = Tokenizer.from_file(str(self.tok_path))
        self.vocab_size = int(self.tok.get_vocab_size())
        if self.vocab_size != int(VOCAB_SIZE_E):
            raise AssertionError(f"Expected vocab_size={VOCAB_SIZE_E}, got {self.vocab_size}")

        pad_id = self.tok.token_to_id("<PAD>")
        bos_id = self.tok.token_to_id("<BOS>")
        eos_id = self.tok.token_to_id("<EOS>")
        unk_id = self.tok.token_to_id("<UNK>")
        if pad_id is None or bos_id is None or eos_id is None or unk_id is None:
            raise AssertionError("Missing required special tokens (<PAD>/<BOS>/<EOS>/<UNK>) in 16K tokenizer")
        if int(eos_id) == int(pad_id):
            raise AssertionError(f"EOS_ID ({eos_id}) must differ from PAD_ID ({pad_id})")
        if int(pad_id) != int(E_PAD_ID) or int(bos_id) != int(E_BOS_ID) or int(eos_id) != int(E_EOS_ID):
            raise AssertionError(
                f"Tokenizer special IDs mismatch: PAD={pad_id} BOS={bos_id} EOS={eos_id} "
                f"(expected {E_PAD_ID}/{E_BOS_ID}/{E_EOS_ID})"
            )
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.unk_id = int(unk_id)
        self._control_ids: set[int] = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        for sp in SPECIAL_TOKENS_E:
            sp_id = self.tok.token_to_id(sp)
            if sp_id is not None:
                self._control_ids.add(int(sp_id))

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        safe_text = sanitize_special_tokens(text)
        return [int(t) for t in self.tok.encode(safe_text).ids if int(t) not in self._control_ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode([int(t) for t in ids], skip_special_tokens=skip_special_tokens)

    def decode_until_eos(self, ids: list[int]) -> str:
        trimmed: list[int] = []
        for raw_tid in ids:
            tid = int(raw_tid)
            if tid == self.eos_id:
                break
            trimmed.append(tid)
        return self.decode(trimmed, skip_special_tokens=True)

    def encode_chat_turns(
        self,
        turns: list[dict[str, str]],
        add_bos: bool = True,
    ) -> dict[str, Any]:
        """Encode plain multi-turn chat (User: ...\\nAssistant: ...<EOS>) with assistant-only mask."""
        full_ids: list[int] = [self.bos_id] if add_bos else []
        loss_mask: list[bool] = [False] if add_bos else []
        turn_spans: list[dict[str, Any]] = []

        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"]).strip()
            nl = "\n" if idx > 0 else ""
            start_idx = len(full_ids)

            if role == "assistant":
                prefix_ids = self.encode(f"{nl}Assistant:")
                body_text = f" {content}" if content else ""
                body_ids = self.encode(body_text) + [self.eos_id]
                full_ids.extend(prefix_ids)
                loss_mask.extend([False] * len(prefix_ids))
                body_start = len(full_ids)
                full_ids.extend(body_ids)
                loss_mask.extend([True] * len(body_ids))
            else:
                role_label = role.capitalize()
                msg_text = f"{nl}{role_label}: {content}" if content else f"{nl}{role_label}:"
                msg_ids = self.encode(msg_text)
                body_start = len(full_ids)
                full_ids.extend(msg_ids)
                loss_mask.extend([False] * len(msg_ids))

            end_idx = len(full_ids)
            turn_spans.append(
                {
                    "turn_idx": idx,
                    "role": role,
                    "start": start_idx,
                    "body_start": body_start,
                    "end": end_idx,
                }
            )
        return {
            "full_ids": full_ids,
            "assistant_only_loss_mask": loss_mask,
            "turn_spans": turn_spans,
        }

    def encode_chat_prompt(
        self,
        turns: list[dict[str, str]],
        add_bos: bool = True,
    ) -> list[int]:
        """Encode conversation prefix and open '\\nAssistant:' (without trailing space for BPE)."""
        full_ids: list[int] = [self.bos_id] if add_bos else []
        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"]).strip()
            nl = "\n" if idx > 0 else ""
            if role == "assistant":
                body_text = f" {content}" if content else ""
                full_ids.extend(self.encode(f"{nl}Assistant:{body_text}"))
                full_ids.append(self.eos_id)
            else:
                role_label = role.capitalize()
                msg_text = f"{nl}{role_label}: {content}" if content else f"{nl}{role_label}:"
                full_ids.extend(self.encode(msg_text))
        open_str = "\nAssistant:" if turns else "Assistant:"
        full_ids.extend(self.encode(open_str))
        return full_ids

    def encode_user_turn_prompt(
        self,
        user_message: str,
        is_first_turn: bool,
    ) -> list[int]:
        """Encode a single user turn prompt for stateful CLI rollout."""
        clean_msg = user_message.strip()
        if is_first_turn:
            return [self.bos_id] + self.encode(f"User: {clean_msg}\nAssistant:")
        return self.encode(f"\nUser: {clean_msg}\nAssistant:")


def _fail_validation(msg: str, *, raise_on_error: bool = False) -> None:
    if raise_on_error:
        raise ValueError(msg)
    print(f"Validation error: {msg}", file=sys.stderr)
    sys.exit(2)


def validate_cli_inputs(
    session_id: str,
    raw_message: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    reset: bool,
    device_str: str = "cpu",
    mint_term: str = "",
    top_k: int = 40,
    repetition_penalty: float = 1.2,
    freq_penalty: float | None = None,
    auto_mint_thresh: float = 0.50,
    raise_on_error: bool = False,
) -> None:
    if not SESSION_ID_RE.fullmatch(session_id):
        _fail_validation(f"session_id {session_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$", raise_on_error=raise_on_error)
    if "\x00" in raw_message or "\x00" in mint_term:
        _fail_validation("message/mint-term contains forbidden NUL byte", raise_on_error=raise_on_error)
    if mint_term:
        clean_mt = mint_term.strip()
        if not clean_mt or len(clean_mt) > 64 or "\n" in mint_term or "\r" in mint_term:
            _fail_validation("mint_term must be 1..64 chars without newlines", raise_on_error=raise_on_error)
        if _SPECIAL_LIT_CI_RE.search(mint_term):
            _fail_validation("raw special-token literals are forbidden in mint_term", raise_on_error=raise_on_error)
        if _ROLE_INJECT_RE.search(mint_term):
            _fail_validation("role-injection prefixes are forbidden in mint_term", raise_on_error=raise_on_error)
    if len(raw_message) > 512:
        _fail_validation(f"message length {len(raw_message)} exceeds 512 chars", raise_on_error=raise_on_error)
    if (not reset) and (not raw_message.strip()):
        _fail_validation("message must be non-empty after stripping whitespace", raise_on_error=raise_on_error)
    if int(max_new_tokens) < 16 or int(max_new_tokens) > 160:
        _fail_validation(f"max_new_tokens={max_new_tokens} must be in [16, 160]", raise_on_error=raise_on_error)
    temp_f = float(temperature)
    if (not math.isfinite(temp_f)) or temp_f < 0.0 or temp_f > 1.2:
        _fail_validation(f"temperature={temperature} must be finite and in [0.0, 1.2]", raise_on_error=raise_on_error)
    top_p_f = float(top_p)
    if (not math.isfinite(top_p_f)) or top_p_f < 0.1 or top_p_f > 1.0:
        _fail_validation(f"top_p={top_p} must be finite and in [0.1, 1.0]", raise_on_error=raise_on_error)
    if int(top_k) < 0 or int(top_k) > 500:
        _fail_validation(f"top_k={top_k} must be in [0, 500]", raise_on_error=raise_on_error)
    rep_f = float(repetition_penalty)
    if (not math.isfinite(rep_f)) or rep_f < 1.0 or rep_f > 2.0:
        _fail_validation(f"repetition_penalty={repetition_penalty} must be finite and in [1.0, 2.0]", raise_on_error=raise_on_error)
    if freq_penalty is not None:
        fp_f = float(freq_penalty)
        if (not math.isfinite(fp_f)) or fp_f < 0.0 or fp_f > 5.0:
            _fail_validation(f"freq_penalty={freq_penalty} must be finite and in [0.0, 5.0]", raise_on_error=raise_on_error)
    amt_f = float(auto_mint_thresh)
    if (not math.isfinite(amt_f)) or amt_f < 0.0 or amt_f > 2.0:
        _fail_validation(f"auto_mint_thresh={auto_mint_thresh} must be finite and in [0.0, 2.0]", raise_on_error=raise_on_error)
    dev_norm = str(device_str).strip().lower()
    if dev_norm != "cpu":
        if dev_norm in ("cuda", "cuda:0") and torch.cuda.is_available():
            pass
        else:
            _fail_validation(f"device={device_str!r} is unsupported or unavailable", raise_on_error=raise_on_error)


def _is_h780m_checkpoint(raw_ckpt: dict[str, Any], sd: dict[str, Any]) -> bool:
    """Detect IMM v1.43 H_780M trunk/live checkpoint format."""
    if str(raw_ckpt.get("arch", "")) == "imm_v1_43_h780m_trunk":
        return True
    if str(raw_ckpt.get("checkpoint_format", "")) == "imm_v1_43_h780m":
        return True
    if str(raw_ckpt.get("model_class", "")) == "IMMH780MTrunkLM":
        return True
    if str(raw_ckpt.get("schema", "")).startswith("imm_v1_43_"):
        return True
    if (
        "norm_shell.ln.weight" in sd
        or "e_ext_ring.e_ext" in sd
        or "layers.0.rehyd_hook.W_rec_out.weight" in sd
        or "layers.1.rho_proj.weight" in sd
    ):
        return True
    cfg = raw_ckpt.get("config")
    if isinstance(cfg, dict) and ("e_ext_slots" in cfg or str(cfg.get("name", "")).startswith(("candidate_", "smoke_cpu"))):
        return True
    if str(raw_ckpt.get("tier", "")) == "H_780M" and ("birth_head.w_down.weight" in sd or "birth_gate_proj.weight" in sd):
        return True
    return False


def _load_h780m_model_from_ckpt(
    raw_ckpt: dict[str, Any],
    sd: dict[str, Any],
    device: torch.device,
) -> Any:
    """Instantiate IMMH780MTrunkLM from checkpoint metadata or sibling module."""
    import importlib

    for mod_name in (
        "imm_v1_43_h780m.h780m_trunk",
        "imm_v1_43_h780m.models_1_43",
        "imm_v1_43_h780m.milestone_sidecar_promoter",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        builder = getattr(mod, "build_h780m_model_from_checkpoint", None)
        if callable(builder):
            return builder(raw_ckpt, sd, device=device)
        cls = getattr(mod, "IMMH780MTrunkLM", None)
        if cls is not None and hasattr(cls, "from_checkpoint"):
            return cls.from_checkpoint(raw_ckpt, sd, device=device)
    raise RuntimeError("IMMH780MTrunkLM builder not available for checkpoint_format='imm_v1_43_h780m'")


def _resolve_model_telemetry_meta(
    raw_ckpt: dict[str, Any],
    sd: dict[str, Any],
    *,
    is_h780m: bool,
    is_v140: bool,
) -> tuple[str, float, str]:
    """Resolve (model_version, tokens_m, checkpoint_format) cleanly across v1.38..v1.43."""
    raw_tokens_m = raw_ckpt.get("tokens_m")
    if isinstance(raw_tokens_m, (int, float)) and math.isfinite(float(raw_tokens_m)):
        tokens_m = float(raw_tokens_m)
    else:
        raw_toks = raw_ckpt.get("tokens_pretrained", raw_ckpt.get("tokens_consumed", 0))
        tokens_m = float(raw_toks) / 1_000_000.0 if isinstance(raw_toks, (int, float)) else 0.0

    if is_h780m:
        ckpt_fmt = str(raw_ckpt.get("checkpoint_format") or "imm_v1_43_h780m")
        model_ver = str(raw_ckpt.get("model_version") or raw_ckpt.get("version") or "imm_v1_43_h780m")
        return model_ver, tokens_m, ckpt_fmt
    if is_v140:
        schema_str = str(raw_ckpt.get("schema", ""))
        default_ver = "imm_v1_41" if "v1_41" in schema_str else "imm_v1_40"
        ckpt_fmt = str(raw_ckpt.get("checkpoint_format") or default_ver)
        model_ver = str(raw_ckpt.get("model_version") or default_ver)
        return model_ver, tokens_m, ckpt_fmt
    default_ver = "imm_v1_39" if "l0.delta_wq.weight" in sd else "imm_v1_38"
    ckpt_fmt = str(raw_ckpt.get("checkpoint_format") or default_ver)
    model_ver = str(raw_ckpt.get("model_version") or default_ver)
    return model_ver, tokens_m, ckpt_fmt


def load_chat_checkpoint(
    ckpt_path: Path,
    fallback_base_ckpt: Path | None,
    device: torch.device,
) -> dict[str, Any]:
    """Load chat SFT checkpoint (or fallback base checkpoint) with strict_load=True."""
    enforce_strict_fp32()
    use_path = ckpt_path
    model_stage = "chat_sft"
    if not use_path.exists():
        if fallback_base_ckpt is not None and fallback_base_ckpt.exists():
            use_path = fallback_base_ckpt
            model_stage = "base_fallback"
        else:
            raise FileNotFoundError(
                f"Neither ckpt_path ({ckpt_path}) nor fallback_base_ckpt ({fallback_base_ckpt}) exists"
            )

    raw = torch.load(use_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise RuntimeError(f"Unexpected checkpoint payload in {use_path}")
    sd = raw.get("model_state_dict", raw.get("model", raw))
    if not isinstance(sd, dict):
        raise RuntimeError(f"Missing state_dict in {use_path}")

    tier_map = {64: "S_250k", 128: "M_1M", 384: "XL_10M", 512: "XXL_30M", 768: "H_150M", 1536: "H_780M"}
    emb_w = sd.get("emb.weight")
    inferred_d = int(emb_w.shape[1]) if isinstance(emb_w, torch.Tensor) and emb_w.dim() == 2 else 384
    tier = str(raw.get("tier") or tier_map.get(inferred_d, "XL_10M"))
    vocab_size = int(raw.get("vocab_size") or (int(emb_w.shape[0]) if isinstance(emb_w, torch.Tensor) else VOCAB_SIZE_E))
    is_h780m = _is_h780m_checkpoint(raw, sd)
    is_v140 = is_h780m or (
        ("birth_head.w_down.weight" in sd)
        or ("birth_gate_proj.weight" in sd)
        or (raw.get("arm") in ("IMM-PureLM-v1.40", "IMM-PureLM-v1.40-WarmV139"))
        or str(raw.get("schema", "")).startswith("imm_v1_40_")
    )
    is_v140_warm_v139 = (not is_h780m) and is_v140 and (
        (raw.get("model_class") == "V140ZeroCrutchWarmV139")
        or (raw.get("arm") == "IMM-PureLM-v1.40-WarmV139")
        or ("l0.delta_wq.weight" in sd)
    )
    gate_w = sd.get("birth_gate_proj.weight")
    n_birth_gate_logits = (
        1 if (isinstance(gate_w, torch.Tensor) and gate_w.dim() == 2 and int(gate_w.shape[0]) == 1) else 2
    )
    legacy_birth_head = not (("birth_head.out_ln.weight" in sd) and ("birth_head.log_scale" in sd))
    if is_h780m:
        model = _load_h780m_model_from_ckpt(raw, sd, device)
        tier = str(getattr(model, "tier_name", tier))
        vocab_size = int(getattr(model, "vocab_size", vocab_size))
        if model_stage == "chat_sft" and "model_stage" not in raw:
            model_stage = "v1_43_h780m_live_sft"
    elif is_v140_warm_v139:
        from imm_v1_40_zero_crutch.models_1_40 import build_v140_warm_v139_model

        model = build_v140_warm_v139_model(
            tier_name=tier,
            device=device,
            vocab_size=vocab_size,
            p_l0_reset=0.0,
            n_birth_gate_logits=n_birth_gate_logits,
            legacy_birth_head=legacy_birth_head,
        )
        if model_stage == "chat_sft" and "model_stage" not in raw:
            model_stage = "v1_40_zero_crutch_sft"
    elif is_v140:
        from imm_v1_40_zero_crutch.models_1_40 import build_v140_model

        model = build_v140_model(
            tier_name=tier,
            device=device,
            vocab_size=vocab_size,
            p_l0_reset=0.0,
            n_birth_gate_logits=n_birth_gate_logits,
            legacy_birth_head=legacy_birth_head,
        )
        if model_stage == "chat_sft" and "model_stage" not in raw:
            model_stage = "v1_40_zero_crutch_sft"
    elif "l0.delta_wq.weight" in sd:
        from imm_v1_39_delta_mixer.models_1_39 import build_v139_model

        model = build_v139_model(
            tier_name=tier,
            device=device,
            vocab_size=vocab_size,
            enforce_band=False,
        )
        if model_stage == "chat_sft" and "model_stage" not in raw:
            model_stage = "v1_39_base"
    else:
        model = build_v138_model(
            IMM_PURELM_CANDIDATE,
            tier_name=tier,
            device=device,
            vocab_size=vocab_size,
            enforce_band=False,
        )
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if is_v140:
        stat_l0 = None
        stat_srot = None
    else:
        stat_l0 = raw.get("stationary_mean_l0")
        if stat_l0 is None and hasattr(model, "stationary_mean_l0"):
            stat_l0 = getattr(model, "stationary_mean_l0")
        stat_srot = raw.get("stationary_mean_srot")
        if stat_srot is None and hasattr(model, "stationary_mean_srot"):
            stat_srot = getattr(model, "stationary_mean_srot")
    sft_schema_version = detect_sft_schema_version(raw, is_v140)
    if is_h780m and not raw.get("sft_schema_version"):
        sft_schema_version = "v1_40_stage_g_clean"
    model_version, tokens_m, checkpoint_format = _resolve_model_telemetry_meta(
        raw, sd, is_h780m=is_h780m, is_v140=is_v140
    )
    return {
        "model": model,
        "tier": tier,
        "vocab_size": vocab_size,
        "ckpt_path": str(use_path),
        "model_stage": str(raw.get("model_stage", model_stage)) if model_stage == "chat_sft" else "base_fallback",
        "model_version": model_version,
        "tokens_m": tokens_m,
        "checkpoint_format": checkpoint_format,
        "sft_schema_version": sft_schema_version,
        "stationary_mean_l0": stat_l0.to(device=device, dtype=torch.float32) if isinstance(stat_l0, torch.Tensor) else None,
        "stationary_mean_srot": stat_srot.to(device=device, dtype=torch.float32) if isinstance(stat_srot, torch.Tensor) else None,
    }


def _compute_mean_trace_sigma(state_bundle: dict[str, Any]) -> float:
    """Compute mean trace(Sigma) across L1 SPD8 booths directly from packed lam_utri."""
    lam_utri = state_bundle["layer_states"][0][6]
    lam = unpack_spd8_upper(lam_utri).to(dtype=torch.float64)
    eye8 = torch.eye(8, dtype=torch.float64, device=lam.device).unsqueeze(0).unsqueeze(0)
    lam_sym = 0.5 * (lam + lam.transpose(-1, -2)) + 1e-8 * eye8
    l_chol = torch.linalg.cholesky(lam_sym)
    sigma = torch.cholesky_inverse(l_chol)
    return float(torch.diagonal(sigma, dim1=-2, dim2=-1).sum(dim=-1).mean().item())


def _apply_l0_wipe_recovery(
    state_bundle: dict[str, Any],
    stationary_mean_l0: torch.Tensor | None,
    stationary_mean_srot: torch.Tensor | None,
    device: torch.device,
) -> dict[str, Any]:
    """Wipe L0 fast state while preserving L1 SPD8 booths, then restore stationary_mean_l0."""
    recovered = wipe_l0_state(state_bundle)
    if stationary_mean_l0 is not None:
        recovered["h_l0_last"] = stationary_mean_l0.view(1, -1).to(device=device, dtype=torch.float32).clone()
    if stationary_mean_srot is not None:
        recovered["s_rot"] = stationary_mean_srot.unsqueeze(0).to(device=device, dtype=torch.float32).clone()
    return recovered


def _is_v140_model(model: torch.nn.Module) -> bool:
    return (
        type(model).__name__ in ("IMMPureLM_v1_40", "V140ZeroCrutchWarmV139", "IMMH780MTrunkLM")
        or bool(getattr(model, "is_v140_compatible", False))
    )


def _v140_clone_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone().cpu().contiguous()
    if isinstance(obj, tuple):
        return tuple(_v140_clone_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_v140_clone_cpu(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _v140_clone_cpu(v) for k, v in obj.items()}
    return obj


def _v140_move_dev(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device=dev).contiguous()
    if isinstance(obj, tuple):
        return tuple(_v140_move_dev(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_v140_move_dev(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _v140_move_dev(v, dev) for k, v in obj.items()}
    return obj


def _v140_l0_norm(model: Any, bundle: dict[str, Any]) -> float:
    sq = float(bundle["conv_ring"].pow(2).sum().item())
    if type(model).__name__ == "V140ZeroCrutchWarmV139":
        for k in ("s_rot", "s_delta", "h_l0_last", "h_stem_last"):
            t = bundle.get(k)
            if isinstance(t, torch.Tensor):
                sq += float(t.pow(2).sum().item())
        return math.sqrt(sq)
    for li, ls in enumerate(bundle["layer_states"]):
        if li not in model.l1_indices:
            for t in ls:
                sq += float(t.pow(2).sum().item())
    return math.sqrt(sq)


def _v140_mean_trace_sigma(model: Any, bundle: dict[str, Any]) -> float:
    if type(model).__name__ == "V140ZeroCrutchWarmV139":
        return _compute_mean_trace_sigma(bundle)
    from imm_v1_40_zero_crutch.triton_kernels_1_40 import unpack_tril_d

    spd_dim = int(getattr(model, "spd_dim", 8))
    vals: list[float] = []
    for li in sorted(model.l1_indices):
        _, l_packed = bundle["layer_states"][li]
        l_mat = unpack_tril_d(l_packed, spd_dim, apply_softplus_diag=False).to(dtype=torch.float64)
        sigma = torch.cholesky_inverse(l_mat)
        vals.append(float(torch.diagonal(sigma, dim1=-2, dim2=-1).sum(dim=-1).mean().item()))
    return float(sum(vals) / len(vals)) if vals else 0.0


def _v140_encode_with_ext(codec: StageEPlainChatCodec, text: str, ext_vocab: dict[str, Any] | None) -> list[int]:
    if not ext_vocab or not ext_vocab.get("piece_map"):
        return codec.encode(text)
    piece_to_id = {str(e["piece"]): int(e["token_id"]) for e in ext_vocab["piece_map"]}
    ordered = sorted(piece_to_id.keys(), key=len, reverse=True)
    pat = re.compile("|".join(re.escape(p) for p in ordered))
    out: list[int] = []
    pos = 0
    for m in pat.finditer(text):
        if m.start() > pos:
            out.extend(codec.encode(text[pos : m.start()]))
        out.append(piece_to_id[m.group(0)])
        pos = m.end()
    if pos < len(text):
        out.extend(codec.encode(text[pos:]))
    return out


def _v140_decode_until_eos(
    codec: StageEPlainChatCodec, ids: list[int], ext_vocab: dict[str, Any] | None
) -> str:
    id_to_piece = (
        {int(e["token_id"]): str(e["piece"]) for e in ext_vocab["piece_map"]}
        if ext_vocab and ext_vocab.get("piece_map")
        else {}
    )
    trimmed: list[int] = []
    for raw_id in ids:
        tid = int(raw_id)
        if tid == codec.eos_id:
            break
        trimmed.append(tid)
    if not id_to_piece:
        return codec.decode(trimmed, skip_special_tokens=True)
    parts: list[str] = []
    buf: list[int] = []
    for tid in trimmed:
        if tid in id_to_piece:
            if buf:
                parts.append(codec.decode(buf, skip_special_tokens=True))
                buf.clear()
            parts.append(id_to_piece[tid])
        else:
            buf.append(tid)
    if buf:
        parts.append(codec.decode(buf, skip_special_tokens=True))
    return "".join(parts)


_WARM_MODEL_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_WARM_CODEC_CACHE: dict[str, StageEPlainChatCodec] = {}


def _get_warm_codec(tok_path: Path = DEFAULT_TOK_PATH) -> StageEPlainChatCodec:
    resolved = resolve_tok_path(tok_path).resolve()
    key = str(resolved)
    if key not in _WARM_CODEC_CACHE:
        _WARM_CODEC_CACHE[key] = StageEPlainChatCodec(resolved)
    return _WARM_CODEC_CACHE[key]


def _enrich_minted_token_entry(
    e: dict[str, Any],
    idx: int,
    codec: StageEPlainChatCodec,
) -> dict[str, Any]:
    token_id = int(e["token_id"])
    piece = str(e["piece"])
    g_score = float(e.get("g_birth_score", 1.0))
    bpe_cnt = int(e.get("bpe_subword_count", len(codec.encode(piece))))
    slot = (
        int(e["e_ext_slot"])
        if "e_ext_slot" in e
        else (token_id - int(VOCAB_SIZE_V140) if token_id >= int(VOCAB_SIZE_V140) else int(idx))
    )
    return {
        "token_id": token_id,
        "piece": piece,
        "g_birth_score": g_score,
        "surface_span": str(e.get("surface_span", piece)),
        "bpe_subword_count": bpe_cnt,
        "e_ext_slot": slot,
        "z_birth_prob": round(g_score, 4),
    }


@torch.no_grad()
def mint_v140_token_with_birth_head(
    model: Any,
    state_bundle: dict[str, Any],
    term: str,
    ext_vocab: dict[str, Any] | None = None,
    codec: StageEPlainChatCodec | None = None,
) -> dict[str, Any]:
    """Zero-crutch g_birth(t) * BirthHead minting from [booth_readout_last; h_last]."""
    clean_term = str(term).strip()
    if not clean_term or len(clean_term) > 64 or "\n" in term or "\r" in term or "\x00" in term:
        raise ValueError("mint term must be 1..64 chars without newlines or NUL bytes")
    if _SPECIAL_LIT_CI_RE.search(term):
        raise ValueError("raw special-token literals are forbidden in mint term")
    if _ROLE_INJECT_RE.search(term):
        raise ValueError("role-injection prefixes are forbidden in mint term")
    booth_ro = state_bundle.get("booth_readout_last")
    h_last = state_bundle.get("h_last")
    h_pool_last = state_bundle.get("h_pool_last")
    h_for_birth = h_pool_last if h_pool_last is not None else h_last
    if booth_ro is None or h_last is None or h_for_birth is None:
        raise RuntimeError("v1.40 state_bundle missing booth_readout_last/h_last for BirthHead minting")

    # Compute learned scalar birth gate g_birth(t) cleanly from last L1 telemetry + h_last
    g_score = 1.0
    l1_layers = [ly for ly in getattr(model, "layers", []) if hasattr(ly, "_last_delta_logdet")]
    dl = getattr(l1_layers[-1], "_last_delta_logdet", None) if l1_layers else None
    mh = getattr(l1_layers[-1], "_last_mahal_innov", None) if l1_layers else None
    if (dl is None or mh is None) and isinstance(getattr(model, "_last_infer_telemetry", None), dict):
        tel = model._last_infer_telemetry
        dl = tel.get("delta_logdet")
        mh = tel.get("mahal_innov")
    if dl is not None and mh is not None and hasattr(model, "birth_gate_proj"):
        gate_in = torch.cat([dl[:, -1, :], mh[:, -1, :], h_last], dim=-1)
        z_out = model.birth_gate_proj(gate_in)
        z_birth = z_out[:, 1] if int(z_out.shape[-1]) >= 2 else z_out[:, 0]
        g_t = torch.sigmoid(z_birth)
        g_score = float(g_t[0].item())
    vec = model.birth_head(booth_ro, h_for_birth)
    if hasattr(model, "norm_shell") and model.norm_shell is not None:
        vec = model.norm_shell(vec)
    vec = vec.reshape(1, -1).contiguous()

    use_codec = codec if codec is not None else (_get_warm_codec(DEFAULT_TOK_PATH) if DEFAULT_TOK_PATH.exists() else None)
    bpe_cnt = int(len(use_codec.encode(clean_term))) if use_codec is not None else 1
    if ext_vocab is None or not ext_vocab.get("piece_map"):
        next_id = int(model.vocab_size)
        slot_idx = next_id - int(VOCAB_SIZE_V140) if next_id >= int(VOCAB_SIZE_V140) else 0
        return {
            "piece_map": [
                {
                    "token_id": next_id,
                    "piece": clean_term,
                    "g_birth_score": g_score,
                    "surface_span": clean_term,
                    "bpe_subword_count": bpe_cnt,
                    "e_ext_slot": slot_idx,
                    "z_birth_prob": round(g_score, 4),
                }
            ],
            "ext_emb": vec,
        }
    for entry in ext_vocab["piece_map"]:
        if str(entry["piece"]) == clean_term:
            return ext_vocab
    next_id = int(model.vocab_size) + len(ext_vocab["piece_map"])
    slot_idx = next_id - int(VOCAB_SIZE_V140) if next_id >= int(VOCAB_SIZE_V140) else len(ext_vocab["piece_map"])
    new_map = list(ext_vocab["piece_map"]) + [
        {
            "token_id": next_id,
            "piece": clean_term,
            "g_birth_score": g_score,
            "surface_span": clean_term,
            "bpe_subword_count": bpe_cnt,
            "e_ext_slot": slot_idx,
            "z_birth_prob": round(g_score, 4),
        }
    ]
    old_emb = ext_vocab["ext_emb"].to(device=vec.device, dtype=vec.dtype)
    new_emb = torch.cat([old_emb, vec], dim=0).contiguous()
    return {"piece_map": new_map, "ext_emb": new_emb}


def _save_v140_session(
    model: Any,
    bundle: dict[str, Any],
    sess_file: Path,
    ext_vocab: dict[str, Any] | None,
) -> int:
    payload = _v140_clone_cpu(bundle)
    if ext_vocab is not None:
        payload["ext_vocab"] = _v140_clone_cpu(ext_vocab)
    payload["schema"] = "imm_v1_40_session_v1"
    payload["signed_by_model"] = SIGNED_BY_MODEL
    payload["expected_tier"] = str(model.tier_name)
    tmp = sess_file.with_name(f".{sess_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, sess_file)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return int(sess_file.stat().st_size)


def _load_v140_session(model: Any, sess_file: Path, dev: torch.device) -> dict[str, Any]:
    payload = torch.load(sess_file, map_location="cpu", weights_only=True)
    if str(payload.get("expected_tier")) != str(model.tier_name):
        raise ValueError(f"Session tier mismatch: file={payload.get('expected_tier')} model={model.tier_name}")
    return _v140_move_dev(payload, dev)


def _resolve_alpha_freq(repetition_penalty: float, freq_penalty: float | None) -> float:
    if freq_penalty is not None:
        return float(freq_penalty)
    rep_p = float(repetition_penalty)
    if rep_p > 1.0:
        return (rep_p - 1.0) * 1.5
    return 0.0


def _extract_v140_write_gate_mean(model: Any) -> float | None:
    vals: list[float] = []
    for ly in getattr(model, "layers", []):
        am = getattr(ly, "_last_a_mean", None)
        if isinstance(am, torch.Tensor):
            vals.append(float(am.item()))
        elif isinstance(am, (int, float)):
            vals.append(float(am))
    if not vals:
        return None
    return float(sum(vals) / len(vals))


@torch.no_grad()
def _run_v140_prefix_with_telemetry(
    model: Any,
    cur_bundle: dict[str, Any] | None,
    pfx_t: torch.Tensor,
    *,
    ext_emb: torch.Tensor | None,
    g_birth_ext: torch.Tensor | None,
) -> tuple[
    dict[str, Any],
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run encode_prefix or advance_session under no_grad and capture (g_bind, g_birth, h_pool, booth_ro)."""
    if cur_bundle is None:
        next_bundle = model.encode_prefix(pfx_t, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
    else:
        _, next_bundle = model.advance_session(cur_bundle, pfx_t, ext_emb=ext_emb, g_birth_ext=g_birth_ext)

    tel = getattr(model, "_last_infer_telemetry", None)
    if isinstance(tel, dict):
        gb = tel.get("g_bind")
        g_br = tel.get("g_birth")
        hp = tel.get("h_pool")
        bro = tel.get("booth_readout")
        g_bind_1d = gb[0] if isinstance(gb, torch.Tensor) else None
        g_birth_1d = g_br[0] if isinstance(g_br, torch.Tensor) else None
        return next_bundle, g_bind_1d, g_birth_1d, hp, bro
    return next_bundle, None, None, None, None


@torch.no_grad()
def _pure_causal_span_mint_2logit(
    model: Any,
    codec: StageEPlainChatCodec,
    step_ids: list[int],
    g_bind_scores: list[float],
    g_birth_scores: list[float],
    h_pool_seq: torch.Tensor,
    booth_ro_seq: torch.Tensor,
    active_span_ids: list[int],
    ext_vocab: dict[str, Any] | None,
    auto_mint_thresh: float,
) -> tuple[dict[str, Any] | None, list[int]]:
    """Pure learned causal span accumulator minting (zero string/length/boundary heuristics)."""
    if not step_ids or not hasattr(model, "birth_head"):
        return ext_vocab, active_span_ids
    thresh = float(auto_mint_thresh)
    base_vocab = int(model.vocab_size)
    skip_ids = {int(codec.pad_id), int(codec.bos_id), int(codec.eos_id)}
    existing_spans: set[tuple[int, ...]] = set()
    existing_pieces: set[str] = set()
    if ext_vocab is not None and ext_vocab.get("piece_map"):
        for entry in ext_vocab["piece_map"]:
            existing_pieces.add(str(entry["piece"]))
            sub_ids = entry.get("sub_ids")
            if isinstance(sub_ids, list) and sub_ids:
                existing_spans.add(tuple(int(x) for x in sub_ids))

    cur_span = [int(x) for x in active_span_ids if 0 <= int(x) < base_vocab and int(x) not in skip_ids]
    for idx, raw_tid in enumerate(step_ids):
        tid = int(raw_tid)
        if tid >= base_vocab or tid in skip_ids:
            cur_span = []
            continue
        if float(g_bind_scores[idx]) >= 0.5:
            cur_span.append(tid)
        else:
            cur_span = [tid]
        if float(g_birth_scores[idx]) <= thresh:
            continue
        span_key = tuple(cur_span)
        if span_key in existing_spans:
            continue
        piece = codec.tok.decode(cur_span)
        if (
            not piece
            or "\x00" in piece
            or _SPECIAL_LIT_CI_RE.search(piece)
            or _ROLE_INJECT_RE.search(piece)
            or piece in existing_pieces
        ):
            continue
        h_pos = h_pool_seq[:, idx, :]
        ro_pos = booth_ro_seq[:, idx, ...]
        vec = model.birth_head(ro_pos, h_pos)
        if hasattr(model, "norm_shell") and model.norm_shell is not None:
            vec = model.norm_shell(vec)
        vec = vec.reshape(1, -1).contiguous()
        g_score = float(g_birth_scores[idx])
        if ext_vocab is None or not ext_vocab.get("piece_map"):
            next_id = base_vocab
            slot_idx = next_id - int(VOCAB_SIZE_V140) if next_id >= int(VOCAB_SIZE_V140) else 0
            ext_vocab = {
                "piece_map": [
                    {
                        "token_id": next_id,
                        "piece": piece,
                        "sub_ids": list(cur_span),
                        "g_birth_score": g_score,
                        "surface_span": piece,
                        "bpe_subword_count": int(len(cur_span)),
                        "e_ext_slot": slot_idx,
                        "z_birth_prob": round(g_score, 4),
                    }
                ],
                "ext_emb": vec,
            }
        else:
            next_id = base_vocab + len(ext_vocab["piece_map"])
            slot_idx = next_id - int(VOCAB_SIZE_V140) if next_id >= int(VOCAB_SIZE_V140) else len(ext_vocab["piece_map"])
            new_map = list(ext_vocab["piece_map"]) + [
                {
                    "token_id": next_id,
                    "piece": piece,
                    "sub_ids": list(cur_span),
                    "g_birth_score": g_score,
                    "surface_span": piece,
                    "bpe_subword_count": int(len(cur_span)),
                    "e_ext_slot": slot_idx,
                    "z_birth_prob": round(g_score, 4),
                }
            ]
            old_emb = ext_vocab["ext_emb"].to(device=vec.device, dtype=vec.dtype)
            ext_vocab = {"piece_map": new_map, "ext_emb": torch.cat([old_emb, vec], dim=0).contiguous()}
        existing_spans.add(span_key)
        existing_pieces.add(piece)
    return ext_vocab, cur_span


@torch.no_grad()
def _mint_single_token_1logit(
    model: Any,
    codec: StageEPlainChatCodec,
    step_ids: list[int],
    g_scores: list[float],
    h_seq: torch.Tensor,
    booth_seq: torch.Tensor,
    ext_vocab: dict[str, Any] | None,
    auto_mint_thresh: float,
) -> dict[str, Any] | None:
    """Pure single-token peak-threshold minting for legacy 1-logit checkpoints (zero string/length heuristics)."""
    if not step_ids or not hasattr(model, "birth_head"):
        return ext_vocab
    thresh = float(auto_mint_thresh)
    if thresh > 1.0:
        return ext_vocab
    base_vocab = int(model.vocab_size)
    skip_ids = {int(codec.pad_id), int(codec.bos_id), int(codec.eos_id)}
    existing_pieces = (
        {str(e["piece"]) for e in ext_vocab["piece_map"]}
        if ext_vocab is not None and ext_vocab.get("piece_map")
        else set()
    )
    for idx, raw_tid in enumerate(step_ids):
        tid = int(raw_tid)
        if tid >= base_vocab or tid in skip_ids:
            continue
        g_score = float(g_scores[idx])
        if g_score <= thresh:
            continue
        piece = codec.tok.decode([tid])
        if (
            not piece
            or "\x00" in piece
            or _SPECIAL_LIT_CI_RE.search(piece)
            or _ROLE_INJECT_RE.search(piece)
            or piece in existing_pieces
        ):
            continue
        h_pos = h_seq[:, idx, :]
        ro_pos = booth_seq[:, idx, ...]
        vec = model.birth_head(ro_pos, h_pos)
        if hasattr(model, "norm_shell") and model.norm_shell is not None:
            vec = model.norm_shell(vec)
        vec = vec.reshape(1, -1).contiguous()
        if ext_vocab is None or not ext_vocab.get("piece_map"):
            next_id = base_vocab
            slot_idx = next_id - int(VOCAB_SIZE_V140) if next_id >= int(VOCAB_SIZE_V140) else 0
            ext_vocab = {
                "piece_map": [
                    {
                        "token_id": next_id,
                        "piece": piece,
                        "sub_ids": [tid],
                        "g_birth_score": g_score,
                        "surface_span": piece,
                        "bpe_subword_count": 1,
                        "e_ext_slot": slot_idx,
                        "z_birth_prob": round(g_score, 4),
                    }
                ],
                "ext_emb": vec,
            }
        else:
            next_id = base_vocab + len(ext_vocab["piece_map"])
            slot_idx = next_id - int(VOCAB_SIZE_V140) if next_id >= int(VOCAB_SIZE_V140) else len(ext_vocab["piece_map"])
            new_map = list(ext_vocab["piece_map"]) + [
                {
                    "token_id": next_id,
                    "piece": piece,
                    "sub_ids": [tid],
                    "g_birth_score": g_score,
                    "surface_span": piece,
                    "bpe_subword_count": 1,
                    "e_ext_slot": slot_idx,
                    "z_birth_prob": round(g_score, 4),
                }
            ]
            old_emb = ext_vocab["ext_emb"].to(device=vec.device, dtype=vec.dtype)
            ext_vocab = {"piece_map": new_map, "ext_emb": torch.cat([old_emb, vec], dim=0).contiguous()}
        existing_pieces.add(piece)
    return ext_vocab


def _sample_v140_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
    *,
    assistant_turn_counts: dict[int, int] | None = None,
    gen_ids: list[int] | None = None,
    top_k: int = 40,
    repetition_penalty: float = 1.2,
    freq_penalty: float | None = None,
    block_4gram: bool = True,
) -> torch.Tensor:
    adj = logits.clone()
    vocab_dim = int(adj.shape[-1])
    alpha_freq = _resolve_alpha_freq(repetition_penalty, freq_penalty)
    if alpha_freq > 0.0 and assistant_turn_counts:
        for tid, cnt in assistant_turn_counts.items():
            tid_i = int(tid)
            if 0 <= tid_i < vocab_dim and int(cnt) > 0:
                adj[0, tid_i] = adj[0, tid_i] - alpha_freq * float(cnt)
    if block_4gram and gen_ids is not None and len(gen_ids) >= 3:
        tri = (int(gen_ids[-3]), int(gen_ids[-2]), int(gen_ids[-1]))
        blocked = {
            int(gen_ids[j + 3])
            for j in range(len(gen_ids) - 3)
            if (int(gen_ids[j]), int(gen_ids[j + 1]), int(gen_ids[j + 2])) == tri
            and 0 <= int(gen_ids[j + 3]) < vocab_dim
        }
        if blocked:
            cand = adj.clone()
            for bid in blocked:
                cand[0, bid] = float("-inf")
            if bool(torch.isfinite(cand).any().item()):
                adj = cand
    if float(temperature) <= 0.0:
        _, next_tok = torch.topk(adj, k=1, dim=-1)
        return next_tok
    scaled = adj / float(temperature)
    k_val = int(top_k)
    if k_val > 0 and k_val < vocab_dim:
        top_vals, _ = torch.topk(scaled, k=k_val, dim=-1)
        kth = top_vals[:, -1:].expand_as(scaled)
        scaled = torch.where(scaled >= kth, scaled, scaled.new_full((), -1e9))
    if float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cumprobs - sorted_probs) > float(top_p)
        keep_first = torch.zeros_like(remove)
        keep_first[..., 0] = True
        remove = remove & (~keep_first)
        filtered = torch.where(remove, sorted_logits.new_full((), -1e9), sorted_logits)
        choice = torch.multinomial(torch.softmax(filtered, dim=-1), num_samples=1, generator=generator)
        return sorted_idx.gather(-1, choice)
    return torch.multinomial(torch.softmax(scaled, dim=-1), num_samples=1, generator=generator)


def _run_v140_chat_turn(
    *,
    t0: float,
    session_id: str,
    clean_user_msg: str,
    model: Any,
    model_stage: str,
    sft_schema_version: str,
    model_version: str = "imm_v1_40",
    tokens_m: float = 0.0,
    checkpoint_format: str = "imm_v1_40",
    tier: str = "",
    codec: StageEPlainChatCodec,
    sess_file: Path,
    dev: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    freq_penalty: float | None,
    block_4gram: bool,
    auto_mint_thresh: float,
    seed: int,
    reset: bool,
    wipe_l0_recover: bool,
    mint_term: str,
) -> dict[str, Any]:
    if not (hasattr(model, "encode_prefix") and hasattr(model, "advance_session")):
        from imm_v1_43_h780m.milestone_sidecar_promoter import ensure_h780m_session_capable

        model = ensure_h780m_session_capable(model)
    has_existing = sess_file.exists() and (not reset)
    ext_vocab: dict[str, Any] | None = None
    active_span_ids: list[int] = []
    if has_existing:
        cur_bundle = _load_v140_session(model, sess_file, dev)
        history: list[dict[str, Any]] = list(cur_bundle.get("history", []))
        turn_index = int(cur_bundle.get("turn_index", len(history))) + 1
        is_first_turn = False
        l0_norm_before = _v140_l0_norm(model, cur_bundle)
        raw_ext = cur_bundle.get("ext_vocab")
        if isinstance(raw_ext, dict) and raw_ext.get("piece_map"):
            ext_vocab = raw_ext
        raw_span = cur_bundle.get("active_span_ids")
        if isinstance(raw_span, list):
            active_span_ids = [int(x) for x in raw_span]
    else:
        cur_bundle = None
        history = []
        turn_index = 1
        is_first_turn = True
        l0_norm_before = 0.0

    is_two_logit = int(getattr(model, "n_birth_gate_logits", 1)) >= 2
    prev_minted_count = (
        int(len(ext_vocab["piece_map"]))
        if (ext_vocab is not None and isinstance(ext_vocab.get("piece_map"), list))
        else 0
    )
    ext_emb = ext_vocab["ext_emb"].to(device=dev) if (ext_vocab and ext_vocab.get("ext_emb") is not None) else None

    l0_wipe_used = False
    if wipe_l0_recover:
        l0_wipe_used = True
        if cur_bundle is None:
            bos_t = torch.tensor([[codec.bos_id]], dtype=torch.long, device=dev)
            cur_bundle = model.encode_prefix(bos_t, ext_emb=ext_emb, g_birth_ext=None)
            is_first_turn = True
        cur_bundle = model.reset_l0_cold(cur_bundle)
        active_span_ids = []
    l0_norm_after_recovery = _v140_l0_norm(model, cur_bundle) if cur_bundle is not None else 0.0

    sys_header = (
        ""
        if sft_schema_version == "v1_40_stage_g_clean"
        else LEGACY_STAGE_D_SYSTEM_HEADER
    )
    if is_first_turn:
        pre_ids = _v140_encode_with_ext(codec, f"{sys_header}User:", ext_vocab)
    else:
        pre_ids = _v140_encode_with_ext(codec, "\nUser:", ext_vocab)
    user_ids = _v140_encode_with_ext(codec, f" {clean_user_msg}", ext_vocab)
    post_ids = _v140_encode_with_ext(codec, "\nAssistant:", ext_vocab)

    if cur_bundle is None:
        pfx = [codec.bos_id] + pre_ids + user_ids + post_ids
        u_start = 1 + len(pre_ids)
    else:
        pfx = pre_ids + user_ids + post_ids
        u_start = len(pre_ids)
    u_end = u_start + len(user_ids)

    gate_weighted_sum = 0.0
    gate_tok_count = 0

    with torch.no_grad():
        pfx_t = torch.tensor([pfx], dtype=torch.long, device=dev)
        cur_bundle, g_bind_seq, g_seq, h_pool_seq, booth_ro_seq = _run_v140_prefix_with_telemetry(
            model,
            cur_bundle,
            pfx_t,
            ext_emb=ext_emb,
            g_birth_ext=None,
        )
        gm = _extract_v140_write_gate_mean(model)
        if gm is not None and len(pfx) > 0:
            gate_weighted_sum += gm * float(len(pfx))
            gate_tok_count += int(len(pfx))

        max_g_birth = 0.0
        if g_seq is not None and int(g_seq.numel()) > 0:
            if is_two_logit:
                max_g_birth = float(torch.amax(g_seq).item())
                if (
                    g_bind_seq is not None
                    and h_pool_seq is not None
                    and booth_ro_seq is not None
                ):
                    ext_vocab, active_span_ids = _pure_causal_span_mint_2logit(
                        model=model,
                        codec=codec,
                        step_ids=pfx,
                        g_bind_scores=[float(x) for x in g_bind_seq.tolist()],
                        g_birth_scores=[float(x) for x in g_seq.tolist()],
                        h_pool_seq=h_pool_seq,
                        booth_ro_seq=booth_ro_seq,
                        active_span_ids=active_span_ids,
                        ext_vocab=ext_vocab,
                        auto_mint_thresh=auto_mint_thresh,
                    )
                    if ext_vocab is not None and ext_vocab.get("ext_emb") is not None:
                        ext_emb = ext_vocab["ext_emb"].to(device=dev)
            else:
                g_slice = g_seq[u_start:u_end] if u_end > u_start else g_seq
                if int(g_slice.numel()) > 0:
                    max_g_birth = float(torch.amax(g_slice).item())
                if (
                    u_end > u_start
                    and h_pool_seq is not None
                    and booth_ro_seq is not None
                    and float(auto_mint_thresh) <= 1.0
                ):
                    ext_vocab = _mint_single_token_1logit(
                        model=model,
                        codec=codec,
                        step_ids=user_ids,
                        g_scores=[float(x) for x in g_seq[u_start:u_end].tolist()],
                        h_seq=h_pool_seq[:, u_start:u_end, :],
                        booth_seq=booth_ro_seq[:, u_start:u_end, ...],
                        ext_vocab=ext_vocab,
                        auto_mint_thresh=auto_mint_thresh,
                    )
                    if ext_vocab is not None and ext_vocab.get("ext_emb") is not None:
                        ext_emb = ext_vocab["ext_emb"].to(device=dev)

    if mint_term.strip():
        ext_vocab = mint_v140_token_with_birth_head(
            model, cur_bundle, mint_term, ext_vocab=ext_vocab, codec=codec
        )
        ext_emb = ext_vocab["ext_emb"].to(device=dev)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) + int(turn_index) * 7919)
    gen_list: list[int] = []
    assistant_turn_counts: dict[int, int] = {}
    eos_stopped = False

    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            logits = model.next_token_logits_from_session(cur_bundle, ext_emb=ext_emb, g_birth_ext=None)
            next_tok = _sample_v140_token(
                logits,
                temperature,
                top_p,
                gen,
                assistant_turn_counts=assistant_turn_counts,
                gen_ids=gen_list,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                freq_penalty=freq_penalty,
                block_4gram=block_4gram,
            )
            tid = int(next_tok[0, 0].item())
            gen_list.append(tid)
            assistant_turn_counts[tid] = assistant_turn_counts.get(tid, 0) + 1
            if tid == codec.eos_id:
                eos_stopped = True
                _, cur_bundle = model.advance_session(
                    cur_bundle, next_tok, ext_emb=ext_emb, g_birth_ext=None
                )
                gm_step = _extract_v140_write_gate_mean(model)
                if gm_step is not None:
                    gate_weighted_sum += gm_step
                    gate_tok_count += 1
                break
            _, cur_bundle = model.advance_session(
                cur_bundle, next_tok, ext_emb=ext_emb, g_birth_ext=None
            )
            gm_step = _extract_v140_write_gate_mean(model)
            if gm_step is not None:
                gate_weighted_sum += gm_step
                gate_tok_count += 1
        if not eos_stopped:
            _, cur_bundle = model.advance_session(
                cur_bundle,
                torch.tensor([[codec.eos_id]], dtype=torch.long, device=dev),
                ext_emb=ext_emb,
                g_birth_ext=None,
            )
            gm_eos = _extract_v140_write_gate_mean(model)
            if gm_eos is not None:
                gate_weighted_sum += gm_eos
                gate_tok_count += 1
    if is_two_logit:
        active_span_ids = []

    mean_write_gate = float(gate_weighted_sum / float(gate_tok_count)) if gate_tok_count > 0 else 0.0
    l0_norm_after = l0_norm_after_recovery if wipe_l0_recover else _v140_l0_norm(model, cur_bundle)
    reply_text = _v140_decode_until_eos(codec, gen_list, ext_vocab).strip()
    mean_trace_sigma = _v140_mean_trace_sigma(model, cur_bundle)
    o1_bytes = int(model.o1_state_bytes(batch_size=1))

    history.append({"turn": int(turn_index), "user": clean_user_msg, "assistant": reply_text})
    cur_bundle["history"] = history
    cur_bundle["turn_index"] = int(turn_index)
    cur_bundle["model_stage"] = model_stage
    cur_bundle["sft_schema_version"] = sft_schema_version
    cur_bundle["o1_state_bytes"] = o1_bytes
    if is_two_logit:
        cur_bundle["active_span_ids"] = list(active_span_ids)
    _save_v140_session(model, cur_bundle, sess_file, ext_vocab=ext_vocab)

    minted_tokens = (
        [_enrich_minted_token_entry(e, idx, codec) for idx, e in enumerate(ext_vocab["piece_map"])]
        if ext_vocab is not None
        else []
    )
    turn_newly_minted_tokens = list(minted_tokens[prev_minted_count:])
    elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
    return {
        "schema": "imm_v1_38_chat_reply_v1",
        "session_id": session_id,
        "turn_index": int(turn_index),
        "user_message": clean_user_msg,
        "reply": reply_text,
        "tokens_generated": int(len(gen_list)),
        "eos_stopped": bool(eos_stopped),
        "o1_state_bytes": o1_bytes,
        "mean_write_gate": mean_write_gate,
        "mean_trace_sigma": mean_trace_sigma,
        "max_g_birth": max_g_birth,
        "l0_wipe_recovery_used": bool(l0_wipe_used),
        "f13_recovery_applied": False,
        "l0_norm_before": l0_norm_before,
        "l0_norm_after": l0_norm_after,
        "elapsed_ms": elapsed_ms,
        "history": history,
        "model_stage": model_stage,
        "model_version": model_version,
        "tokens_m": tokens_m,
        "checkpoint_format": checkpoint_format,
        "tier": tier or str(getattr(model, "tier_name", "")),
        "sft_schema_version": sft_schema_version,
        "minted_tokens": minted_tokens,
        "turn_newly_minted_tokens": turn_newly_minted_tokens,
        "total_minted_tokens": int(len(minted_tokens)),
        "signed_by_model": SIGNED_BY_MODEL,
    }


def run_chat_cli_turn(
    *,
    session_id: str,
    message: str,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    fallback_base_ckpt: Path | None = DEFAULT_FALLBACK_BASE_CKPT,
    tok_path: Path = DEFAULT_TOK_PATH,
    sessions_dir: Path = DEFAULT_SESSIONS_DIR,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.2,
    freq_penalty: float | None = None,
    block_4gram: bool = True,
    auto_mint_thresh: float = 0.50,
    seed: int = 101,
    reset: bool = False,
    wipe_l0_recover: bool = False,
    device_str: str = "cpu",
    mint_term: str = "",
    preloaded_model_ctx: dict[str, Any] | None = None,
    preloaded_codec: StageEPlainChatCodec | None = None,
    raise_on_validation_error: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    validate_cli_inputs(
        session_id=session_id,
        raw_message=message,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        reset=reset,
        device_str=device_str,
        mint_term=mint_term,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        freq_penalty=freq_penalty,
        auto_mint_thresh=auto_mint_thresh,
        raise_on_error=raise_on_validation_error,
    )
    enforce_strict_fp32()
    dev = torch.device(device_str)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    sess_file = sessions_dir / f"{session_id}.pt"

    codec = preloaded_codec if preloaded_codec is not None else StageEPlainChatCodec(tok_path)
    loaded = (
        preloaded_model_ctx
        if preloaded_model_ctx is not None
        else load_chat_checkpoint(ckpt_path, fallback_base_ckpt, dev)
    )
    model = loaded["model"]
    tier = str(loaded.get("tier", ""))
    model_stage = loaded["model_stage"]
    model_version = str(loaded.get("model_version", "imm_v1_38"))
    tokens_m = float(loaded.get("tokens_m", 0.0))
    checkpoint_format = str(loaded.get("checkpoint_format", model_version))
    sft_schema_version = str(loaded.get("sft_schema_version", "v1_38_stage_e"))
    stat_l0: torch.Tensor | None = loaded["stationary_mean_l0"]
    stat_srot: torch.Tensor | None = loaded["stationary_mean_srot"]

    with session_file_lock(sessions_dir, session_id):
        if reset and sess_file.exists():
            sess_file.unlink()

        if reset and not message.strip():
            elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
            return {
                "schema": "imm_v1_38_chat_reply_v1",
                "session_id": session_id,
                "turn_index": 0,
                "user_message": "",
                "reply": "",
                "tokens_generated": 0,
                "eos_stopped": False,
                "o1_state_bytes": 0,
                "mean_write_gate": 0.0,
                "mean_trace_sigma": 0.0,
                "max_g_birth": 0.0,
                "l0_wipe_recovery_used": False,
                "f13_recovery_applied": False,
                "l0_norm_before": 0.0,
                "l0_norm_after": 0.0,
                "elapsed_ms": elapsed_ms,
                "history": [],
                "model_stage": model_stage,
                "model_version": model_version,
                "tokens_m": tokens_m,
                "checkpoint_format": checkpoint_format,
                "tier": tier,
                "sft_schema_version": sft_schema_version,
                "minted_tokens": [],
                "turn_newly_minted_tokens": [],
                "total_minted_tokens": 0,
                "signed_by_model": SIGNED_BY_MODEL,
            }

        if _is_v140_model(model):
            return _run_v140_chat_turn(
                t0=t0,
                session_id=session_id,
                clean_user_msg=message.strip(),
                model=model,
                model_stage=model_stage,
                sft_schema_version=sft_schema_version,
                model_version=model_version,
                tokens_m=tokens_m,
                checkpoint_format=checkpoint_format,
                tier=tier,
                codec=codec,
                sess_file=sess_file,
                dev=dev,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                freq_penalty=freq_penalty,
                block_4gram=block_4gram,
                auto_mint_thresh=auto_mint_thresh,
                seed=seed,
                reset=reset,
                wipe_l0_recover=wipe_l0_recover,
                mint_term=mint_term,
            )

        ext_vocab: dict[str, Any] | None = None
        active_model: Any = model
        has_existing = sess_file.exists() and (not reset)
        if has_existing:
            cur_bundle = load_session(model, sess_file, dev)
            history: list[dict[str, Any]] = list(cur_bundle.get("history", []))
            turn_index = int(cur_bundle.get("turn_index", len(history))) + 1
            is_first_turn = False
            l0_norm_before = float(torch.linalg.vector_norm(cur_bundle["h_l0_last"].reshape(-1)).item())
            raw_ext = cur_bundle.get("ext_vocab")
            if raw_ext and raw_ext.get("piece_map"):
                from imm_v1_39_delta_mixer.token_birth_v_plus_1 import DynamicVocabWrapper

                wrapper = DynamicVocabWrapper(model, codec)
                wrapper.import_ext_vocab(raw_ext)
                active_model = wrapper
                ext_vocab = wrapper.export_ext_vocab()
        else:
            cur_bundle = None
            history = []
            turn_index = 1
            is_first_turn = True
            l0_norm_before = 0.0

        l0_wipe_used = False
        f13_recovery_applied = False
        if wipe_l0_recover:
            l0_wipe_used = True
            if cur_bundle is None:
                bos_t = torch.tensor([[codec.bos_id]], dtype=torch.long, device=dev)
                cur_bundle = init_session_state(active_model, bos_t)
                is_first_turn = True
            cur_bundle = _apply_l0_wipe_recovery(
                cur_bundle,
                stat_l0,
                stat_srot,
                dev,
            )
            f13_recovery_applied = bool(stat_l0 is not None or stat_srot is not None)

        prev_legacy_minted = len(ext_vocab["piece_map"]) if ext_vocab is not None else 0
        clean_user_msg = message.strip()
        if cur_bundle is None:
            prompt_ids = (
                active_model.encode_user_turn_prompt_with_ext(clean_user_msg, is_first_turn=True)
                if ext_vocab is not None
                else codec.encode_user_turn_prompt(clean_user_msg, is_first_turn=True)
            )
            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            cur_bundle = init_session_state(active_model, prompt_t)
        else:
            if is_first_turn:
                # BOS was already seeded into cur_bundle during wipe_l0_recover on fresh session
                prompt_ids = (
                    active_model.encode_with_ext(f"User: {clean_user_msg}\nAssistant:")
                    if ext_vocab is not None
                    else codec.encode(f"User: {clean_user_msg}\nAssistant:")
                )
            else:
                prompt_ids = (
                    active_model.encode_user_turn_prompt_with_ext(clean_user_msg, is_first_turn=False)
                    if ext_vocab is not None
                    else codec.encode_user_turn_prompt(clean_user_msg, is_first_turn=False)
                )
            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            _, cur_bundle = advance_session_prefix(active_model, cur_bundle, prompt_t)

        # Apply F13 stationary_mean_l0 carrier recovery directly to h_l0_last so it affects generation logits
        if wipe_l0_recover and stat_l0 is not None:
            cur_bundle["h_l0_last"] = (
                0.5 * cur_bundle["h_l0_last"] + 0.5 * stat_l0.view(1, -1).to(device=dev, dtype=cur_bundle["h_l0_last"].dtype)
            ).contiguous()
        l0_norm_after_recovery = float(torch.linalg.vector_norm(cur_bundle["h_l0_last"].reshape(-1)).item())

        l1_layer = model.layers[0]
        prompt_gate_mean = (
            float(l1_layer._last_a_mean.item())
            if getattr(l1_layer, "_last_a_mean", None) is not None
            else 0.0
        )
        prompt_tok_cnt = int(len(prompt_ids))

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + int(turn_index) * 7919)

        with torch.no_grad():
            gen_ids, cur_bundle = generate_from_session(
                active_model,
                cur_bundle,
                prompt_ids=None,
                max_new_tokens=int(max_new_tokens),
                eos_token_id=codec.eos_id,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                repetition_penalty=float(repetition_penalty),
                generator=gen,
            )
            gen_list = [int(t) for t in gen_ids[0].tolist()]
            eos_stopped = codec.eos_id in gen_list

            # Ensure cur_bundle state advances cleanly through the final token and <EOS>
            # so the next turn sees "...<EOS>\nUser: ...".
            tail_advance: list[int] = []
            if not eos_stopped and gen_list:
                tail_advance.append(gen_list[-1])
            tail_advance.append(codec.eos_id)
            tail_t = torch.tensor([tail_advance], dtype=torch.long, device=dev)
            _, cur_bundle = advance_session_prefix(active_model, cur_bundle, tail_t)

        tail_gate_mean = (
            float(l1_layer._last_a_mean.item())
            if getattr(l1_layer, "_last_a_mean", None) is not None
            else prompt_gate_mean
        )
        tail_cnt = int(len(tail_advance))
        tot_gate_cnt = prompt_tok_cnt + tail_cnt
        mean_write_gate = (
            float((prompt_gate_mean * prompt_tok_cnt + tail_gate_mean * tail_cnt) / float(tot_gate_cnt))
            if tot_gate_cnt > 0
            else 0.0
        )
        l0_norm_after = (
            l0_norm_after_recovery
            if wipe_l0_recover
            else float(torch.linalg.vector_norm(cur_bundle["h_l0_last"].reshape(-1)).item())
        )

        reply_text = (
            active_model.decode_until_eos_with_ext(gen_list).strip()
            if ext_vocab is not None
            else codec.decode_until_eos(gen_list).strip()
        )
        mean_trace_sigma = _compute_mean_trace_sigma(cur_bundle)
        o1_bytes = int(cur_bundle["o1_state_bytes"])

        history.append(
            {
                "turn": int(turn_index),
                "user": clean_user_msg,
                "assistant": reply_text,
            }
        )
        cur_bundle["history"] = history
        cur_bundle["turn_index"] = int(turn_index)
        cur_bundle["model_stage"] = model_stage
        save_session(active_model, cur_bundle, sess_file, ext_vocab=ext_vocab)

    minted_tokens = (
        [_enrich_minted_token_entry(e, idx, codec) for idx, e in enumerate(ext_vocab["piece_map"])]
        if ext_vocab is not None
        else []
    )
    elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
    return {
        "schema": "imm_v1_38_chat_reply_v1",
        "session_id": session_id,
        "turn_index": int(turn_index),
        "user_message": clean_user_msg,
        "reply": reply_text,
        "tokens_generated": int(len(gen_list)),
        "eos_stopped": bool(eos_stopped),
        "o1_state_bytes": o1_bytes,
        "mean_write_gate": mean_write_gate,
        "mean_trace_sigma": mean_trace_sigma,
        "max_g_birth": 0.0,
        "l0_wipe_recovery_used": bool(l0_wipe_used),
        "f13_recovery_applied": bool(f13_recovery_applied),
        "l0_norm_before": l0_norm_before,
        "l0_norm_after": l0_norm_after,
        "elapsed_ms": elapsed_ms,
        "history": history,
        "model_stage": model_stage,
        "model_version": model_version,
        "tokens_m": tokens_m,
        "checkpoint_format": checkpoint_format,
        "tier": tier,
        "sft_schema_version": sft_schema_version,
        "minted_tokens": minted_tokens,
        "turn_newly_minted_tokens": minted_tokens[prev_legacy_minted:],
        "total_minted_tokens": int(len(minted_tokens)),
        "signed_by_model": SIGNED_BY_MODEL,
    }


def _get_warm_model_ctx(
    ckpt_path: Path,
    fallback_base_ckpt: Path | None,
    dev: torch.device,
) -> tuple[dict[str, Any], str]:
    """Maintain a 1-entry resident CPU model cache keyed by (resolved_path, mtime_ns, size)."""
    effective_path = ckpt_path
    if not effective_path.exists():
        if fallback_base_ckpt is not None and fallback_base_ckpt.exists():
            effective_path = fallback_base_ckpt
        else:
            raise FileNotFoundError(
                f"Neither ckpt_path ({ckpt_path}) nor fallback_base_ckpt ({fallback_base_ckpt}) exists"
            )
    resolved = effective_path.resolve()
    st = resolved.stat()
    cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    if cache_key not in _WARM_MODEL_CACHE:
        _WARM_MODEL_CACHE.clear()
        gc.collect()
        loaded = load_chat_checkpoint(ckpt_path, fallback_base_ckpt, dev)
        _WARM_MODEL_CACHE[cache_key] = loaded
    return _WARM_MODEL_CACHE[cache_key], str(resolved)


def serve_jsonl_daemon(
    *,
    default_ckpt_path: Path = DEFAULT_CKPT_PATH,
    default_fallback_base_ckpt: Path | None = DEFAULT_FALLBACK_BASE_CKPT,
    default_tok_path: Path = DEFAULT_TOK_PATH,
    default_sessions_dir: Path = DEFAULT_SESSIONS_DIR,
) -> None:
    """Persistent Zero-CUDA CPU JSONL chat daemon reading requests on stdin and writing replies on stdout."""
    env_threads_raw = os.environ.get("OMP_NUM_THREADS", "").strip()
    try:
        target_threads = int(env_threads_raw) if env_threads_raw else min(4, os.cpu_count() or 4)
    except ValueError:
        target_threads = min(4, os.cpu_count() or 4)
    torch.set_num_threads(max(1, min(target_threads, os.cpu_count() or 4)))
    enforce_strict_fp32()
    dev = torch.device("cpu")

    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("JSONL request must be a JSON object")
            op = str(req.get("op", "chat")).strip().lower()
            if op == "ping":
                cached_ckpt = next(iter(_WARM_MODEL_CACHE.keys()))[0] if _WARM_MODEL_CACHE else None
                resp: dict[str, Any] = {
                    "ok": True,
                    "pong": True,
                    "cached_ckpt": cached_ckpt,
                    "device": "cpu",
                }
            elif op == "chat":
                p = req["params"] if isinstance(req.get("params"), dict) else req
                raw_ckpt = p.get("ckpt_path", p.get("checkpoint", p.get("ckpt")))
                ckpt_p = Path(raw_ckpt) if raw_ckpt else Path(default_ckpt_path)
                if "fallback_base_ckpt" in p:
                    fb_raw = p["fallback_base_ckpt"]
                    fb_p = Path(fb_raw) if fb_raw else None
                else:
                    fb_p = default_fallback_base_ckpt if raw_ckpt is None else None
                tok_p = Path(p.get("tok_path") or default_tok_path)
                sess_dir = Path(p.get("sessions_dir") or default_sessions_dir)
                codec = _get_warm_codec(tok_p)
                loaded_ctx, _ = _get_warm_model_ctx(ckpt_p, fb_p, dev)
                out = run_chat_cli_turn(
                    session_id=str(p.get("session_id", "")),
                    message=str(p.get("message", "")),
                    ckpt_path=ckpt_p,
                    fallback_base_ckpt=fb_p,
                    tok_path=tok_p,
                    sessions_dir=sess_dir,
                    max_new_tokens=int(96 if p.get("max_new_tokens") is None else p["max_new_tokens"]),
                    temperature=float(0.7 if p.get("temperature") is None else p["temperature"]),
                    top_p=float(0.9 if p.get("top_p") is None else p["top_p"]),
                    top_k=int(40 if p.get("top_k") is None else p["top_k"]),
                    repetition_penalty=float(1.2 if p.get("repetition_penalty") is None else p["repetition_penalty"]),
                    freq_penalty=(
                        None if p.get("freq_penalty") is None else float(p["freq_penalty"])
                    ),
                    block_4gram=bool(True if p.get("block_4gram") is None else p["block_4gram"]),
                    auto_mint_thresh=float(0.50 if p.get("auto_mint_thresh") is None else p["auto_mint_thresh"]),
                    seed=int(101 if p.get("seed") is None else p["seed"]),
                    reset=bool(p.get("reset", False)),
                    wipe_l0_recover=bool(p.get("wipe_l0_recover", False)),
                    device_str="cpu",
                    mint_term=str(p.get("mint_term", "")),
                    preloaded_model_ctx=loaded_ctx,
                    preloaded_codec=codec,
                    raise_on_validation_error=True,
                )
                resp = {"ok": True, "result": out}
            else:
                raise ValueError(f"Unsupported op {op!r}; expected 'ping' or 'chat'")
        except ValueError as exc:
            resp = {"ok": False, "error": str(exc), "status_code": 400}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage E/v1.40/v1.43 IMM-PureLM Stateful Chat CLI")
    p.add_argument("--session-id", default="", help="Session ID matching ^[A-Za-z0-9_-]{1,64}$")
    p.add_argument("--message", default="", help="User message (max 512 chars, non-empty unless --reset)")
    p.add_argument("--ckpt-path", "--checkpoint", "--ckpt", dest="ckpt_path", type=Path, default=DEFAULT_CKPT_PATH)
    p.add_argument("--fallback-base-ckpt", type=Path, default=DEFAULT_FALLBACK_BASE_CKPT)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--repetition-penalty", "--rep-penalty", dest="repetition_penalty", type=float, default=1.2)
    p.add_argument(
        "--freq-penalty",
        type=float,
        default=None,
        help="Count-scaled assistant-turn frequency penalty (default: derived from repetition-penalty)",
    )
    p.add_argument("--no-4gram-block", action="store_true", help="Disable intra-turn 4-gram repeat blocking")
    p.add_argument(
        "--auto-mint-thresh",
        type=float,
        default=0.50,
        help="Autonomous g_birth(t) minting threshold (>1.0 disables)",
    )
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--wipe-l0-recover", action="store_true")
    p.add_argument("--mint-term", default="", help="Optional novel term to mint via BirthHead (v1.40)")
    p.add_argument(
        "--serve-jsonl",
        action="store_true",
        help="Run persistent warm Zero-CUDA CPU JSONL worker on stdin/stdout",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.serve_jsonl:
        serve_jsonl_daemon(
            default_ckpt_path=Path(args.ckpt_path),
            default_fallback_base_ckpt=Path(args.fallback_base_ckpt) if args.fallback_base_ckpt else None,
            default_tok_path=Path(args.tok_path),
            default_sessions_dir=Path(args.sessions_dir),
        )
        return
    if not str(args.session_id).strip():
        parser.error("--session-id is required unless --serve-jsonl is set")
    try:
        out = run_chat_cli_turn(
            session_id=str(args.session_id),
            message=str(args.message),
            ckpt_path=Path(args.ckpt_path),
            fallback_base_ckpt=Path(args.fallback_base_ckpt) if args.fallback_base_ckpt else None,
            tok_path=Path(args.tok_path),
            sessions_dir=Path(args.sessions_dir),
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            top_k=int(args.top_k),
            repetition_penalty=float(args.repetition_penalty),
            freq_penalty=(None if args.freq_penalty is None else float(args.freq_penalty)),
            block_4gram=(not bool(args.no_4gram_block)),
            auto_mint_thresh=float(args.auto_mint_thresh),
            seed=int(args.seed),
            reset=bool(args.reset),
            wipe_l0_recover=bool(args.wipe_l0_recover),
            device_str=str(args.device),
            mint_term=str(args.mint_term),
        )
    except FileNotFoundError as exc:
        print(f"Checkpoint/file error: {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
