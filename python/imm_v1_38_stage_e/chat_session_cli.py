"""Fast CPU Stateful O(1) Multi-Turn Chat CLI for Stage E XL_10M IMM-PureLM."""

from __future__ import annotations

import argparse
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


def _fail_validation(msg: str) -> None:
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
) -> None:
    if not SESSION_ID_RE.fullmatch(session_id):
        _fail_validation(f"session_id {session_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$")
    if "\x00" in raw_message or "\x00" in mint_term:
        _fail_validation("message/mint-term contains forbidden NUL byte")
    if mint_term:
        clean_mt = mint_term.strip()
        if not clean_mt or len(clean_mt) > 64 or "\n" in mint_term or "\r" in mint_term:
            _fail_validation("mint_term must be 1..64 chars without newlines")
        if _SPECIAL_LIT_CI_RE.search(mint_term):
            _fail_validation("raw special-token literals are forbidden in mint_term")
        if _ROLE_INJECT_RE.search(mint_term):
            _fail_validation("role-injection prefixes are forbidden in mint_term")
    if len(raw_message) > 512:
        _fail_validation(f"message length {len(raw_message)} exceeds 512 chars")
    if (not reset) and (not raw_message.strip()):
        _fail_validation("message must be non-empty after stripping whitespace")
    if int(max_new_tokens) < 16 or int(max_new_tokens) > 160:
        _fail_validation(f"max_new_tokens={max_new_tokens} must be in [16, 160]")
    temp_f = float(temperature)
    if (not math.isfinite(temp_f)) or temp_f < 0.0 or temp_f > 1.2:
        _fail_validation(f"temperature={temperature} must be finite and in [0.0, 1.2]")
    top_p_f = float(top_p)
    if (not math.isfinite(top_p_f)) or top_p_f < 0.1 or top_p_f > 1.0:
        _fail_validation(f"top_p={top_p} must be finite and in [0.1, 1.0]")
    if int(top_k) < 0 or int(top_k) > 500:
        _fail_validation(f"top_k={top_k} must be in [0, 500]")
    rep_f = float(repetition_penalty)
    if (not math.isfinite(rep_f)) or rep_f < 1.0 or rep_f > 2.0:
        _fail_validation(f"repetition_penalty={repetition_penalty} must be finite and in [1.0, 2.0]")
    dev_norm = str(device_str).strip().lower()
    if dev_norm != "cpu":
        if dev_norm in ("cuda", "cuda:0") and torch.cuda.is_available():
            pass
        else:
            _fail_validation(f"device={device_str!r} is unsupported or unavailable")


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

    tier_map = {64: "S_250k", 128: "M_1M", 384: "XL_10M", 512: "XXL_30M", 768: "H_150M"}
    emb_w = sd.get("emb.weight")
    inferred_d = int(emb_w.shape[1]) if isinstance(emb_w, torch.Tensor) and emb_w.dim() == 2 else 384
    tier = str(raw.get("tier") or tier_map.get(inferred_d, "XL_10M"))
    vocab_size = int(raw.get("vocab_size") or (int(emb_w.shape[0]) if isinstance(emb_w, torch.Tensor) else VOCAB_SIZE_E))
    is_v140 = (
        ("birth_head.w_down.weight" in sd)
        or ("birth_gate_proj.weight" in sd)
        or (raw.get("arm") in ("IMM-PureLM-v1.40", "IMM-PureLM-v1.40-WarmV139"))
        or str(raw.get("schema", "")).startswith("imm_v1_40_")
    )
    is_v140_warm_v139 = is_v140 and (
        (raw.get("model_class") == "V140ZeroCrutchWarmV139")
        or (raw.get("arm") == "IMM-PureLM-v1.40-WarmV139")
        or ("l0.delta_wq.weight" in sd)
    )
    if is_v140_warm_v139:
        from imm_v1_40_zero_crutch.models_1_40 import build_v140_warm_v139_model

        model = build_v140_warm_v139_model(
            tier_name=tier,
            device=device,
            vocab_size=vocab_size,
            p_l0_reset=0.0,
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
    return {
        "model": model,
        "tier": tier,
        "vocab_size": vocab_size,
        "ckpt_path": str(use_path),
        "model_stage": str(raw.get("model_stage", model_stage)) if model_stage == "chat_sft" else "base_fallback",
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
    return type(model).__name__ in ("IMMPureLM_v1_40", "V140ZeroCrutchWarmV139")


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


@torch.no_grad()
def mint_v140_token_with_birth_head(
    model: Any,
    state_bundle: dict[str, Any],
    term: str,
    ext_vocab: dict[str, Any] | None = None,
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
    if booth_ro is None or h_last is None:
        raise RuntimeError("v1.40 state_bundle missing booth_readout_last/h_last for BirthHead minting")

    # Compute learned scalar birth gate g_birth(t) cleanly from last L1 telemetry + h_last
    g_score = 1.0
    l1_layers = [ly for ly in getattr(model, "layers", []) if hasattr(ly, "_last_delta_logdet")]
    if l1_layers and hasattr(model, "birth_gate_proj"):
        last_l1 = l1_layers[-1]
        dl = getattr(last_l1, "_last_delta_logdet", None)
        mh = getattr(last_l1, "_last_mahal_innov", None)
        if dl is not None and mh is not None:
            gate_in = torch.cat([dl[:, -1, :], mh[:, -1, :], h_last], dim=-1)
            g_t = torch.sigmoid(model.birth_gate_proj(gate_in)).squeeze(-1)
            g_score = float(g_t[0].item())
    vec = model.birth_head(booth_ro, h_last).reshape(1, -1).contiguous()

    if ext_vocab is None or not ext_vocab.get("piece_map"):
        next_id = int(model.vocab_size)
        return {
            "piece_map": [{"token_id": next_id, "piece": clean_term, "g_birth_score": g_score}],
            "ext_emb": vec,
        }
    for entry in ext_vocab["piece_map"]:
        if str(entry["piece"]) == clean_term:
            return ext_vocab
    next_id = int(model.vocab_size) + len(ext_vocab["piece_map"])
    new_map = list(ext_vocab["piece_map"]) + [{"token_id": next_id, "piece": clean_term, "g_birth_score": g_score}]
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


def _sample_v140_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
    *,
    seen_ids: list[int] | None = None,
    top_k: int = 40,
    repetition_penalty: float = 1.2,
) -> torch.Tensor:
    adj = logits.clone()
    rep_p = float(repetition_penalty)
    if rep_p > 1.0 and seen_ids:
        uniq = sorted(set(seen_ids[-64:]))
        idx_t = torch.tensor(uniq, dtype=torch.long, device=logits.device)
        vals = adj[0, idx_t]
        adj[0, idx_t] = torch.where(vals > 0.0, vals / rep_p, vals * rep_p)
    if float(temperature) <= 0.0:
        _, next_tok = torch.topk(adj, k=1, dim=-1)
        return next_tok
    scaled = adj / float(temperature)
    k_val = int(top_k)
    if k_val > 0 and k_val < int(scaled.shape[-1]):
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
    codec: StageEPlainChatCodec,
    sess_file: Path,
    dev: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
    reset: bool,
    wipe_l0_recover: bool,
    mint_term: str,
) -> dict[str, Any]:
    has_existing = sess_file.exists() and (not reset)
    ext_vocab: dict[str, Any] | None = None
    if has_existing:
        cur_bundle = _load_v140_session(model, sess_file, dev)
        history: list[dict[str, Any]] = list(cur_bundle.get("history", []))
        turn_index = int(cur_bundle.get("turn_index", len(history))) + 1
        is_first_turn = False
        l0_norm_before = _v140_l0_norm(model, cur_bundle)
        raw_ext = cur_bundle.get("ext_vocab")
        if isinstance(raw_ext, dict) and raw_ext.get("piece_map"):
            ext_vocab = raw_ext
    else:
        cur_bundle = None
        history = []
        turn_index = 1
        is_first_turn = True
        l0_norm_before = 0.0

    def _ext_g_tensor(ev: dict[str, Any] | None) -> torch.Tensor | None:
        if not ev or not ev.get("piece_map"):
            return None
        return torch.tensor(
            [float(e.get("g_birth_score", 1.0)) for e in ev["piece_map"]],
            device=dev,
            dtype=torch.float32,
        )

    ext_emb = ext_vocab["ext_emb"].to(device=dev) if (ext_vocab and ext_vocab.get("ext_emb") is not None) else None
    g_birth_ext = _ext_g_tensor(ext_vocab)

    l0_wipe_used = False
    if wipe_l0_recover:
        l0_wipe_used = True
        if cur_bundle is None:
            bos_t = torch.tensor([[codec.bos_id]], dtype=torch.long, device=dev)
            cur_bundle = model.encode_prefix(bos_t, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
            is_first_turn = True
        cur_bundle = model.reset_l0_cold(cur_bundle)
    l0_norm_after_recovery = _v140_l0_norm(model, cur_bundle) if cur_bundle is not None else 0.0

    if cur_bundle is None:
        pfx = [codec.bos_id] + _v140_encode_with_ext(codec, f"User: {clean_user_msg}\nAssistant:", ext_vocab)
        cur_bundle = model.encode_prefix(
            torch.tensor([pfx], dtype=torch.long, device=dev), ext_emb=ext_emb, g_birth_ext=g_birth_ext
        )
    else:
        if is_first_turn:
            pfx = _v140_encode_with_ext(codec, f"User: {clean_user_msg}\nAssistant:", ext_vocab)
        else:
            pfx = _v140_encode_with_ext(codec, f"\nUser: {clean_user_msg}\nAssistant:", ext_vocab)
        _, cur_bundle = model.advance_session(
            cur_bundle, torch.tensor([pfx], dtype=torch.long, device=dev), ext_emb=ext_emb, g_birth_ext=g_birth_ext
        )

    if mint_term.strip():
        ext_vocab = mint_v140_token_with_birth_head(model, cur_bundle, mint_term, ext_vocab=ext_vocab)
        ext_emb = ext_vocab["ext_emb"].to(device=dev)
        g_birth_ext = _ext_g_tensor(ext_vocab)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) + int(turn_index) * 7919)
    gen_list: list[int] = []
    seen_ids: list[int] = list(pfx)
    eos_stopped = False
    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            logits = model.next_token_logits_from_session(cur_bundle, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
            next_tok = _sample_v140_token(
                logits,
                temperature,
                top_p,
                gen,
                seen_ids=seen_ids,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
            tid = int(next_tok[0, 0].item())
            gen_list.append(tid)
            seen_ids.append(tid)
            if tid == codec.eos_id:
                eos_stopped = True
                _, cur_bundle = model.advance_session(
                    cur_bundle, next_tok, ext_emb=ext_emb, g_birth_ext=g_birth_ext
                )
                break
            _, cur_bundle = model.advance_session(
                cur_bundle, next_tok, ext_emb=ext_emb, g_birth_ext=g_birth_ext
            )
        if not eos_stopped:
            _, cur_bundle = model.advance_session(
                cur_bundle,
                torch.tensor([[codec.eos_id]], dtype=torch.long, device=dev),
                ext_emb=ext_emb,
                g_birth_ext=g_birth_ext,
            )

    l0_norm_after = l0_norm_after_recovery if wipe_l0_recover else _v140_l0_norm(model, cur_bundle)
    reply_text = _v140_decode_until_eos(codec, gen_list, ext_vocab).strip()
    mean_trace_sigma = _v140_mean_trace_sigma(model, cur_bundle)
    o1_bytes = int(model.o1_state_bytes(batch_size=1))

    history.append({"turn": int(turn_index), "user": clean_user_msg, "assistant": reply_text})
    cur_bundle["history"] = history
    cur_bundle["turn_index"] = int(turn_index)
    cur_bundle["model_stage"] = model_stage
    cur_bundle["o1_state_bytes"] = o1_bytes
    _save_v140_session(model, cur_bundle, sess_file, ext_vocab=ext_vocab)

    minted_tokens = (
        [{"token_id": int(e["token_id"]), "piece": str(e["piece"])} for e in ext_vocab["piece_map"]]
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
        "mean_write_gate": 0.0,
        "mean_trace_sigma": mean_trace_sigma,
        "l0_wipe_recovery_used": bool(l0_wipe_used),
        "f13_recovery_applied": False,
        "l0_norm_before": l0_norm_before,
        "l0_norm_after": l0_norm_after,
        "elapsed_ms": elapsed_ms,
        "history": history,
        "model_stage": model_stage,
        "minted_tokens": minted_tokens,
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
    seed: int = 101,
    reset: bool = False,
    wipe_l0_recover: bool = False,
    device_str: str = "cpu",
    mint_term: str = "",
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
    )
    enforce_strict_fp32()
    dev = torch.device(device_str)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    sess_file = sessions_dir / f"{session_id}.pt"

    codec = StageEPlainChatCodec(tok_path)
    loaded = load_chat_checkpoint(ckpt_path, fallback_base_ckpt, dev)
    model = loaded["model"]
    model_stage = loaded["model_stage"]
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
                "l0_wipe_recovery_used": False,
                "f13_recovery_applied": False,
                "l0_norm_before": 0.0,
                "l0_norm_after": 0.0,
                "elapsed_ms": elapsed_ms,
                "history": [],
                "model_stage": model_stage,
                "minted_tokens": [],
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
                codec=codec,
                sess_file=sess_file,
                dev=dev,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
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
        [{"token_id": int(e["token_id"]), "piece": str(e["piece"])} for e in ext_vocab["piece_map"]]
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
        "l0_wipe_recovery_used": bool(l0_wipe_used),
        "f13_recovery_applied": bool(f13_recovery_applied),
        "l0_norm_before": l0_norm_before,
        "l0_norm_after": l0_norm_after,
        "elapsed_ms": elapsed_ms,
        "history": history,
        "model_stage": model_stage,
        "minted_tokens": minted_tokens,
        "total_minted_tokens": int(len(minted_tokens)),
        "signed_by_model": SIGNED_BY_MODEL,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage E XL_10M IMM-PureLM Stateful Chat CLI")
    p.add_argument("--session-id", required=True, help="Session ID matching ^[A-Za-z0-9_-]{1,64}$")
    p.add_argument("--message", default="", help="User message (max 512 chars, non-empty unless --reset)")
    p.add_argument("--ckpt-path", "--checkpoint", dest="ckpt_path", type=Path, default=DEFAULT_CKPT_PATH)
    p.add_argument("--fallback-base-ckpt", type=Path, default=DEFAULT_FALLBACK_BASE_CKPT)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--repetition-penalty", type=float, default=1.2)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--wipe-l0-recover", action="store_true")
    p.add_argument("--mint-term", default="", help="Optional novel term to mint via BirthHead (v1.40)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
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
