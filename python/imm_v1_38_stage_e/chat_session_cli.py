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

import torch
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
) -> None:
    if not SESSION_ID_RE.fullmatch(session_id):
        _fail_validation(f"session_id {session_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$")
    if "\x00" in raw_message:
        _fail_validation("message contains forbidden NUL byte")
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

    tier_map = {64: "S_250k", 128: "M_1M", 384: "XL_10M", 512: "XXL_30M"}
    emb_w = sd.get("emb.weight")
    inferred_d = int(emb_w.shape[1]) if isinstance(emb_w, torch.Tensor) and emb_w.dim() == 2 else 384
    tier = str(raw.get("tier") or tier_map.get(inferred_d, "XL_10M"))
    vocab_size = int(raw.get("vocab_size") or (int(emb_w.shape[0]) if isinstance(emb_w, torch.Tensor) else VOCAB_SIZE_E))
    if "l0.delta_wq.weight" in sd:
        from imm_v1_39_delta_mixer.models_1_39 import build_v139_model

        model: torch.nn.Module = build_v139_model(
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
    seed: int = 101,
    reset: bool = False,
    wipe_l0_recover: bool = False,
    device_str: str = "cpu",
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
    p.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    p.add_argument("--fallback-base-ckpt", type=Path, default=DEFAULT_FALLBACK_BASE_CKPT)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--wipe-l0-recover", action="store_true")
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
            seed=int(args.seed),
            reset=bool(args.reset),
            wipe_l0_recover=bool(args.wipe_l0_recover),
            device_str=str(args.device),
        )
    except FileNotFoundError as exc:
        print(f"Checkpoint/file error: {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
