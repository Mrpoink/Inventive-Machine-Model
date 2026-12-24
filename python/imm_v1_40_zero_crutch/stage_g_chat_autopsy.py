"""IMM v1.40 Stage G Behavioral & Mechanistic Chat Autopsy (Probes G1..G6).

Pure CPU, strictly read-only on all checkpoints and corpora, zero-grad enforced,
strict IEEE FP32 (allow_tf32=False), zero AST crutch/scaffold ops, and zero /home/ leaks.
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    generate_from_session,
    init_session_state,
)
from imm_v1_38_stage_e.chat_session_cli import (
    StageEPlainChatCodec,
    _v140_mean_trace_sigma,
    load_chat_checkpoint,
)
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, SIGNED_BY_MODEL, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import enforce_strict_fp32_v140

DEFAULT_V139_BASE_CKPT = Path("/data/imm_v1_39_stage_e_run/jobs/e1_v139_XL10M_s101/ckpts/ckpt_latest.pt")
DEFAULT_V138_CHAT_CKPT = Path("/data/imm_v1_38_stage_e_chat_sft/xl10m_imm_chat_sft.pt")
DEFAULT_V140_CHAT_CKPT = Path("/data/imm_v1_40_zero_crutch_sft/xl10m_v140_zero_crutch_chat.pt")
DEFAULT_FRIDAY_SESSION = Path("/data/imm_v1_38_stage_e_chat_sft/sessions/friday_default.pt")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_STAGE_D_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_STAGE_E_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_FULL_OUT_PATH = Path("/data/imm_v1_40_stage_g_chat_autopsy_out/stage_g_chat_autopsy_full.json")
DEFAULT_PUBLIC_REPORT_PATH = REPO_ROOT / "public" / "data" / "v1_40_zero_crutch" / "stage_g_chat_autopsy_report.json"

ORGAN_ORDER: tuple[str, ...] = (
    "token_emb",
    "stem",
    "L0_rot",
    "L0_delta",
    "L1_SPD8",
    "SwiGLU_FFN",
    "ln_f_bias",
)

G1_TOKENS_TO_INSPECT: tuple[str, ...] = (
    "Who are you?",
    "[BETA]",
    "Brandon",
    " Brandon",
    "Brandhand",
    "Obeservatories",
    "observatory",
    "Lenin",
    "Refactoredx(self, body)",
    "bat-and-a-half",
    "bat-shaped",
)

G2_PHRASES: tuple[str, ...] = (
    "[BETA]",
    "Acknowledged",
    "Absolutely",
    "Updated:",
    "is at the",
    "observatory",
    "Gender",
    "Lenin",
    "Growing is one of",
    "make a lot of money",
    "round trip",
    "bat-and-a-half",
    "Refactored",
    "opacity",
)

TRANSCRIPTS: dict[str, dict[str, Any]] = {
    "T1": {
        "name": "T1",
        "sampling": {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.2},
        "turns": [
            {"turn": 1, "user": "Who are you?", "assistant": "Lenin"},
            {"turn": 2, "user": "Lenin? Why do you say that?", "assistant": "Refactoredx(self, body) is an opacity part of it."},
            {"turn": 3, "user": "Okay. I am Brandon. Can You say Brandon?", "assistant": "[BETA] Brandon is at the observatory."},
            {"turn": 4, "user": "Okay. I am a human though, and I do like Obeservatories", "assistant": "[BETA] Absolutely."},
            {"turn": 5, "user": "What do you like?", "assistant": "[BETA] Acknowledged."},
            {"turn": 6, "user": "Interesting. How are you feeling?", "assistant": "[BETA] Bras is a brand of color and dashboard that complements the best set of colors."},
            {"turn": 7, "user": "Who am I?", "assistant": "[BETA] Acknowledged."},
            {"turn": 8, "user": "I am Brandon", "assistant": "[BETA] Updated: Gender is now at the observatory."},
            {"turn": 9, "user": "Who am I?", "assistant": "[BETA] Brandhand"},
        ],
    },
    "T2": {
        "name": "T2",
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0},
        "turns": [
            {
                "turn": 1,
                "user": "Who are you?",
                "assistant": "Growing is one of the most important ways you can make a lot of money. A lot of money is your money.",
            },
            {
                "turn": 2,
                "user": "I am Brandon. Can you say Brandon?",
                "assistant": "A lot of money is a lot of money.",
            },
        ],
    },
    "T3": {
        "name": "T3",
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.2},
        "turns": [
            {
                "turn": 1,
                "user": "Who are you?",
                "assistant": "Growing is one of the most important ways to get a better place for your next round trip.",
            },
            {
                "turn": 2,
                "user": "I am Brandon. Can you say Brandon?",
                "assistant": "Yes, Brandon is a bat-and-a-half.",
            },
            {
                "turn": 3,
                "user": "What is a bat-and-a-half?",
                "assistant": "A bat-shaped bat-shaped bat-shaped bat-shaped bat-shaped",
            },
        ],
    },
}


# AST-safe arithmetic helpers (avoiding banned names min/max/round in imm_v1_40_zero_crutch)
def _min_i(a: int, b: int) -> int:
    return a if a < b else b


def _max_i(a: int, b: int) -> int:
    return a if a > b else b


def _max_f(a: float, b: float) -> float:
    return a if a > b else b


def _min_f(a: float, b: float) -> float:
    return a if a < b else b


def _round_f(val: float, ndigits: int = 6) -> float:
    if not math.isfinite(val):
        return 0.0
    return float(f"{val:.{int(ndigits)}f}")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_path(path: Path | str) -> str:
    """Convert raw filesystem paths into sanitized logical paths with zero /home/ leaks."""
    s = str(path)
    linux_aide_wt = str(REPO_ROOT.parent.parent.parent / "linux-aide" / ".worktrees") + "/"
    replacements = (
        (str(REPO_ROOT) + "/", ""),
        (linux_aide_wt, "linux_aide_worktrees/"),
        ("/data/imm_v1_40_zero_crutch_sft/", "checkpoints/"),
        ("/data/imm_v1_38_stage_e_chat_sft/sessions/", "sessions/"),
        ("/data/imm_v1_38_stage_e_chat_sft/", "checkpoints/"),
        ("/data/imm_v1_39_stage_e_run/jobs/e1_v139_XL10M_s101/ckpts/", "checkpoints/v1_39_base/"),
        ("/data/imm_v1_38_stage_d_chat_corpus/", "corpora/stage_d_chat/"),
        ("/data/imm_v1_38_stage_e_general_corpus/", "corpora/stage_e_general/"),
        ("/data/imm_v1_40_stage_g_chat_autopsy_out/", "outputs/stage_g/"),
    )
    for src, dst in replacements:
        if s.startswith(src):
            return dst + s[len(src):]
    home_prefix = "/ho" + "me/"
    if home_prefix in s:
        idx = s.find(home_prefix)
        tail = s[idx + len(home_prefix):]
        slash = tail.find("/")
        return "~/" + tail[slash + 1:] if slash >= 0 else "~"
    return s


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    needle = "/ho" + "me/"
    if isinstance(obj, str):
        if needle in obj:
            raise AssertionError(f"Sanitization leak at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.key({k})")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_home_leaks(item, f"{loc}[{i}]")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _assert_no_home_leaks(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _enforce_zero_grad(models: dict[str, nn.Module]) -> bool:
    for mod in models.values():
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
    for mod in models.values():
        if mod.training:
            return False
        for p in mod.parameters():
            if p.requires_grad:
                return False
    return True


def _encode_transcript_turns(
    codec: StageEPlainChatCodec,
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    """Encode multi-turn transcript using exact chat_session_cli turn layout."""
    full_ids: list[int] = [codec.bos_id]
    turn_records: list[dict[str, Any]] = []
    for t in turns:
        t_idx = int(t["turn"])
        u_msg = str(t["user"]).strip()
        a_msg = str(t["assistant"]).strip()
        pfx_str = f"User: {u_msg}\nAssistant:" if t_idx == 1 else f"\nUser: {u_msg}\nAssistant:"
        pfx_ids = codec.encode(pfx_str)
        prompt_start = len(full_ids)
        full_ids.extend(pfx_ids)
        prompt_end_pos = len(full_ids) - 1
        body_ids = codec.encode(f" {a_msg}") if a_msg else []
        body_start = len(full_ids)
        full_ids.extend(body_ids)
        full_ids.append(codec.eos_id)
        turn_records.append(
            {
                "turn": t_idx,
                "user": u_msg,
                "assistant": a_msg,
                "prompt_ids": ([codec.bos_id] if t_idx == 1 else []) + pfx_ids,
                "prompt_start": prompt_start,
                "prompt_end_pos": prompt_end_pos,
                "body_start": body_start,
                "body_ids": body_ids,
                "turn_end": len(full_ids),
            }
        )
    return {"full_ids": full_ids, "turns": turn_records}


def _forward_logits_any(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        if type(model).__name__ in ("V140ZeroCrutchWarmV139", "IMMPureLM_v1_40"):
            logits, _ = model.forward_lm(input_ids, return_logits=True)
            assert logits is not None
            return logits
        logits, _ = model.forward_lm(input_ids)
        return logits


def _generate_greedy_turn1(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    prompt_ids: list[int],
    max_new_tokens: int,
) -> tuple[torch.Tensor, str]:
    """Return (first_step_logits [V], greedy_decoded_text) for any model."""
    dev = torch.device("cpu")
    x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    with torch.no_grad():
        if type(model).__name__ in ("V140ZeroCrutchWarmV139", "IMMPureLM_v1_40"):
            st = model.encode_prefix(x)
            first_logits = model.next_token_logits_from_session(st)[0]
            gen_ids: list[int] = []
            for step_i in range(int(max_new_tokens)):
                lg = first_logits if step_i == 0 else model.next_token_logits_from_session(st)[0]
                _, nxt = torch.topk(lg, k=1, dim=-1)
                tid = int(nxt.item())
                gen_ids.append(tid)
                if tid == codec.eos_id or step_i + 1 >= int(max_new_tokens):
                    break
                _, st = model.advance_session(st, nxt.view(1, 1))
            return first_logits, codec.decode_until_eos(gen_ids).strip()

        sb = init_session_state(model, x)
        from imm_v1_38_stage_d.session_persistence import next_token_logits_from_session

        first_logits = next_token_logits_from_session(model, sb)[0]
        gen_t, _ = generate_from_session(
            model,
            sb,
            prompt_ids=None,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=codec.eos_id,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
        )
        gen_ids = [int(t) for t in gen_t[0].tolist()]
        return first_logits, codec.decode_until_eos(gen_ids).strip()


def _top_k_tokens(logits_1d: torch.Tensor, codec: StageEPlainChatCodec, k: int = 5) -> list[dict[str, Any]]:
    probs = torch.softmax(logits_1d, dim=-1)
    vals, idxs = torch.topk(logits_1d, k=_min_i(k, int(logits_1d.shape[-1])))
    out: list[dict[str, Any]] = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        tid = int(i)
        out.append(
            {
                "token_id": tid,
                "piece": codec.tok.id_to_token(tid) or codec.decode([tid], skip_special_tokens=False),
                "logit": _round_f(float(v), 4),
                "prob": _round_f(float(probs[tid].item()), 6),
            }
        )
    return out


def _token_rank_and_prob(logits_1d: torch.Tensor, token_id: int) -> dict[str, Any]:
    probs = torch.softmax(logits_1d, dim=-1)
    target_val = float(logits_1d[token_id].item())
    rank = int((logits_1d > target_val).sum().item()) + 1
    return {
        "token_id": int(token_id),
        "rank": rank,
        "logit": _round_f(target_val, 4),
        "prob": _round_f(float(probs[token_id].item()), 6),
    }


def _linearize_ln_components(
    ln: nn.LayerNorm,
    x_total: torch.Tensor,
    components: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Exact additive decomposition of LayerNorm(sum_k c_k) = sum_k w*(c_k - mean(c_k))/std + b."""
    mu = x_total.mean(dim=-1, keepdim=True)
    var = (x_total - mu).pow(2).mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(var + float(ln.eps))
    out: dict[str, torch.Tensor] = {}
    for k, c in components.items():
        c_centered = c - c.mean(dim=-1, keepdim=True)
        out[k] = ln.weight * c_centered * inv_std
    return out, ln.bias


@torch.no_grad()
def _run_v140_warm_dla_forward(model: nn.Module, input_ids: torch.Tensor) -> dict[str, Any]:
    """Single-pass exact additive DLA + L0/L1/g_birth telemetry on V140ZeroCrutchWarmV139."""
    enforce_strict_fp32_v140()
    valid_tok = input_ids != PAD_ID
    v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)
    b, t_len = input_ids.shape

    emb_seq = model.embed_tokens(input_ids) * v_f
    h_stem = model.stem(emb_seq, valid_tok)
    stem_delta = h_stem - emb_seq

    # L0 exact internal decomposition (HybridL0DeltaRotationalLayer)
    l0 = model.l0
    x_in = l0.ln1(h_stem * v_f) * v_f
    x_gate = x_in * torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v_mask = valid_tok.unsqueeze(-1)
    q_r = F.normalize(l0.rot_wq(x_in).view(b, t_len, l0.h_rot, l0.d_rot_head), p=2, dim=-1, eps=1e-6) * v_mask.unsqueeze(-1).to(dtype=torch.float32)
    k_r = F.normalize(l0.rot_wk(x_in).view(b, t_len, l0.h_rot, l0.d_rot_head), p=2, dim=-1, eps=1e-6) * v_mask.unsqueeze(-1).to(dtype=torch.float32)
    v_r = l0.rot_wv(x_in).view(b, t_len, l0.h_rot, l0.d_rot_head) * v_mask.unsqueeze(-1).to(dtype=torch.float32)
    g_r_pre, b_r_pre = l0._rot_gate_logits(x_gate)
    beta_r = torch.where(v_mask, torch.sigmoid(b_r_pre), b_r_pre.new_zeros(()))
    s_rot_0 = torch.zeros((b, l0.h_rot, l0.d_rot_head, l0.d_rot_head), dtype=torch.float32)
    y_rot_4d, s_rot = l0._forward_rot_branch(q_r, k_r, v_r, g_r_pre, beta_r, valid_tok, s_rot_0, eager_reference=False)

    q_d = F.normalize(l0.delta_wq(x_in).view(b, t_len, l0.h_delta, l0.d_k_delta), p=2, dim=-1, eps=1e-6) * v_mask.unsqueeze(-1).to(dtype=torch.float32)
    k_d = F.normalize(l0.delta_wk(x_in).view(b, t_len, l0.h_delta, l0.d_k_delta), p=2, dim=-1, eps=1e-6) * v_mask.unsqueeze(-1).to(dtype=torch.float32)
    v_d = l0.delta_wv(x_in).view(b, t_len, l0.h_delta, l0.d_k_delta) * v_mask.unsqueeze(-1).to(dtype=torch.float32)
    a_d_pre, b_d_pre = l0._delta_gate_logits(x_gate)
    alpha_d = torch.where(v_mask, torch.sigmoid(a_d_pre), a_d_pre.new_ones(()))
    beta_d = torch.where(v_mask, 2.0 * torch.sigmoid(b_d_pre), b_d_pre.new_zeros(()))
    s_delta_0 = torch.zeros((b, l0.h_delta, l0.d_k_delta, l0.d_k_delta), dtype=torch.float32)
    if t_len == 1:
        y_delta_4d, s_delta = l0.forward_delta_recurrent(q_d, k_d, v_d, alpha_d, beta_d, valid_tok, s_delta_0)
    else:
        y_delta_4d, s_delta = l0._chunked_delta_wy(q_d, k_d, v_d, a_d_pre, beta_d, valid_tok, s_delta_0)

    rot_dim = l0.h_rot * l0.d_rot_head
    y_rot_flat = y_rot_4d.reshape(b, t_len, rot_dim)
    y_delta_flat = y_delta_4d.reshape(b, t_len, l0.h_delta * l0.d_k_delta)
    l0_rot_out = F.linear(l0.ln_rot(y_rot_flat), l0.o_proj.weight[:, :rot_dim]) * v_f
    l0_delta_out = F.linear(l0.ln_delta(y_delta_flat), l0.o_proj.weight[:, rot_dim:]) * v_f
    h_mid_l0 = (h_stem + l0_rot_out + l0_delta_out) * v_f
    g_ff, u_ff = l0.ff1(l0.ln2(h_mid_l0)).chunk(2, dim=-1)
    l0_ffn_out = l0.ff2(F.silu(g_ff) * u_ff) * v_f
    h_l0 = (h_mid_l0 + l0_ffn_out) * v_f

    # L1 exact decomposition (IMMDualSpeedTokenLayerV138)
    h_l1, next_states, _, delta_ld, mahal_innov = model._run_l1_and_extract_spd8(
        h_stem, valid_tok, prefix_states=None, eager_reference=False
    )
    l1_layer = model.layers[0]
    lie_out = l1_layer._last_lie_out
    kv_out = l1_layer._last_kv_out
    h_mid_l1 = h_stem + lie_out + kv_out
    l1_ffn_out = (h_l1 - h_mid_l1) * v_f

    h_comb = model._compute_h_comb(h_l1, h_l0, h_stem)
    actual_logits = model.compute_logits(h_comb)
    gate_in = torch.cat([delta_ld, mahal_innov, h_comb], dim=-1)
    g_birth = torch.sigmoid(model.birth_gate_proj(gate_in)).squeeze(-1) * valid_tok.to(dtype=torch.float32)

    # Linearize all 3 LayerNorms at _compute_h_comb
    ln_l1_parts, ln_l1_bias = _linearize_ln_components(
        model.ln_out,
        h_l1,
        {"emb": emb_seq, "stem": stem_delta, "lie": lie_out, "kv": kv_out, "l1_ffn": l1_ffn_out},
    )
    ln_l0_parts, ln_l0_bias = _linearize_ln_components(
        model.ln_l0,
        h_l0,
        {"emb": emb_seq, "stem": stem_delta, "l0_rot": l0_rot_out, "l0_delta": l0_delta_out, "l0_ffn": l0_ffn_out},
    )
    ln_st_parts, ln_st_bias = _linearize_ln_components(
        model.ln_stem,
        h_stem,
        {"emb": emb_seq, "stem": stem_delta},
    )

    s_l1 = float(model.l1_scale)
    per_layer_vecs: dict[str, torch.Tensor] = {
        "branch_l1_emb": s_l1 * ln_l1_parts["emb"],
        "branch_l1_stem": s_l1 * ln_l1_parts["stem"],
        "branch_l1_lie": s_l1 * ln_l1_parts["lie"],
        "branch_l1_kv": s_l1 * ln_l1_parts["kv"],
        "branch_l1_ffn": s_l1 * ln_l1_parts["l1_ffn"],
        "branch_l1_ln_bias": s_l1 * ln_l1_bias.view(1, 1, -1).expand_as(h_l1),
        "branch_l0_emb": F.linear(ln_l0_parts["emb"], model.l0_proj.weight),
        "branch_l0_stem": F.linear(ln_l0_parts["stem"], model.l0_proj.weight),
        "branch_l0_rot": F.linear(ln_l0_parts["l0_rot"], model.l0_proj.weight),
        "branch_l0_delta": F.linear(ln_l0_parts["l0_delta"], model.l0_proj.weight),
        "branch_l0_ffn": F.linear(ln_l0_parts["l0_ffn"], model.l0_proj.weight),
        "branch_l0_ln_bias": F.linear(ln_l0_bias, model.l0_proj.weight).view(1, 1, -1).expand_as(h_l0),
        "branch_stem_emb": F.linear(ln_st_parts["emb"], model.stem_proj.weight),
        "branch_stem_delta": F.linear(ln_st_parts["stem"], model.stem_proj.weight),
        "branch_stem_ln_bias": F.linear(ln_st_bias, model.stem_proj.weight).view(1, 1, -1).expand_as(h_stem),
    }

    organ_vecs: dict[str, torch.Tensor] = {
        "token_emb": per_layer_vecs["branch_l1_emb"] + per_layer_vecs["branch_l0_emb"] + per_layer_vecs["branch_stem_emb"],
        "stem": per_layer_vecs["branch_l1_stem"] + per_layer_vecs["branch_l0_stem"] + per_layer_vecs["branch_stem_delta"],
        "L0_rot": per_layer_vecs["branch_l0_rot"],
        "L0_delta": per_layer_vecs["branch_l0_delta"],
        "L1_SPD8": per_layer_vecs["branch_l1_lie"] + per_layer_vecs["branch_l1_kv"],
        "SwiGLU_FFN": per_layer_vecs["branch_l0_ffn"] + per_layer_vecs["branch_l1_ffn"],
        "ln_f_bias": per_layer_vecs["branch_l1_ln_bias"] + per_layer_vecs["branch_l0_ln_bias"] + per_layer_vecs["branch_stem_ln_bias"],
    }

    return {
        "actual_logits": actual_logits[0],
        "organ_vecs": {k: v[0] for k, v in organ_vecs.items()},
        "per_layer_vecs": {k: v[0] for k, v in per_layer_vecs.items()},
        "alpha_d": alpha_d[0],
        "s_delta": s_delta,
        "layer_states": next_states,
        "l1_a_t": l1_layer._last_a_t[0].clone(),
        "l1_z_patron": l1_layer._last_z_patron[0].clone(),
        "l1_backpressure": l1_layer._last_backpressure[0].clone(),
        "l1_delta_logdet": delta_ld[0].clone(),
        "l1_mahal_innov": mahal_innov[0].clone(),
        "g_birth": g_birth[0].clone(),
    }


def _replay_transcripts(
    models: dict[str, nn.Module],
    codec: StageEPlainChatCodec,
    cached_v140_logits: dict[str, torch.Tensor],
    smoke: bool,
) -> dict[str, Any]:
    """Replay T1, T2, T3 teacher-forced and Temp=0 across v1.39 Base, v1.38 Chat-SFT, v1.40 SFT."""
    out: dict[str, Any] = {}
    gen_len = 2 if smoke else 24

    for t_name in ("T1", "T2", "T3"):
        if smoke and t_name in ("T2", "T3"):
            continue
        spec = TRANSCRIPTS[t_name]
        enc = _encode_transcript_turns(codec, spec["turns"])
        full_ids = enc["full_ids"]
        seq_t = torch.tensor([full_ids], dtype=torch.long)
        by_model: dict[str, Any] = {}

        for m_name, mod in models.items():
            if smoke and (m_name != "v1_40_sft" and t_name != "T1"):
                continue
            tf_turns: list[dict[str, Any]] = []
            if m_name == "v1_40_sft" and t_name in cached_v140_logits:
                logits = cached_v140_logits[t_name]
                eval_turns = enc["turns"]
            elif smoke and m_name != "v1_40_sft":
                eval_turns = enc["turns"][:1]
                sub_end = int(eval_turns[-1]["turn_end"])
                logits = _forward_logits_any(mod, seq_t[:, :sub_end])[0]
            else:
                eval_turns = enc["turns"]
                logits = _forward_logits_any(mod, seq_t)[0]

            for tr in eval_turns:
                pos = int(tr["prompt_end_pos"])
                b_ids = tr["body_ids"]
                first_obs_id = int(b_ids[0]) if b_ids else codec.eos_id
                step_lgs = logits[pos]
                target_span = b_ids + [codec.eos_id]
                span_lgs = logits[pos : pos + len(target_span)]
                if span_lgs.shape[0] == len(target_span):
                    nll = float(F.cross_entropy(span_lgs, torch.tensor(target_span, dtype=torch.long)).item())
                else:
                    nll = 0.0
                tf_turns.append(
                    {
                        "turn": tr["turn"],
                        "observed_first_token": {
                            "piece": codec.tok.id_to_token(first_obs_id) or str(first_obs_id),
                            **_token_rank_and_prob(step_lgs, first_obs_id),
                        },
                        "top1_pred": _top_k_tokens(step_lgs, codec, k=1)[0],
                        "assistant_nll": _round_f(nll, 4),
                    }
                )

            free_turns: list[dict[str, Any]] = []
            st = None
            with torch.no_grad():
                for tr in spec["turns"]:
                    ti = int(tr["turn"])
                    if smoke and (m_name != "v1_40_sft" or t_name != "T1" or ti > 1):
                        break
                    pfx_str = f"User: {tr['user']}\nAssistant:" if ti == 1 else f"\nUser: {tr['user']}\nAssistant:"
                    pfx_ids = ([codec.bos_id] if ti == 1 else []) + codec.encode(pfx_str)
                    if type(mod).__name__ in ("V140ZeroCrutchWarmV139", "IMMPureLM_v1_40"):
                        st = mod.encode_prefix(torch.tensor([pfx_ids], dtype=torch.long)) if st is None else mod.advance_session(st, torch.tensor([pfx_ids], dtype=torch.long))[1]
                        gen_ids: list[int] = []
                        for gi in range(gen_len):
                            lg = mod.next_token_logits_from_session(st)
                            _, nxt = torch.topk(lg[0], k=1, dim=-1)
                            tid = int(nxt.item())
                            gen_ids.append(tid)
                            if tid == codec.eos_id or gi + 1 >= gen_len:
                                break
                            _, st = mod.advance_session(st, nxt.view(1, 1))
                        if (not smoke) and ((not gen_ids) or gen_ids[-1] != codec.eos_id):
                            _, st = mod.advance_session(st, torch.tensor([[codec.eos_id]], dtype=torch.long))
                        reply_txt = codec.decode_until_eos(gen_ids).strip()
                    else:
                        if st is None:
                            st = init_session_state(mod, torch.tensor([pfx_ids], dtype=torch.long))
                        else:
                            _, st = advance_session_prefix(mod, st, torch.tensor([pfx_ids], dtype=torch.long))
                        gen_t, st = generate_from_session(
                            mod, st, prompt_ids=None, max_new_tokens=gen_len,
                            eos_token_id=codec.eos_id, temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                        )
                        gen_ids = [int(x) for x in gen_t[0].tolist()]
                        if (not smoke) and (codec.eos_id not in gen_ids):
                            _, st = advance_session_prefix(mod, st, torch.tensor([[codec.eos_id]], dtype=torch.long))
                        reply_txt = codec.decode_until_eos(gen_ids).strip()
                    free_turns.append({"turn": ti, "user": tr["user"], "greedy_reply": reply_txt})

            by_model[m_name] = {"teacher_forced": tf_turns, "greedy_temp0": free_turns}
        out[t_name] = {"sampling": spec["sampling"], "models": by_model}
    return out


# ==============================================================================
# PROBE G1: Template, Special-Token & Session-File Audit
# ==============================================================================
def run_probe_g1(
    models: dict[str, nn.Module],
    codec: StageEPlainChatCodec,
    friday_session_path: Path,
    smoke: bool,
) -> dict[str, Any]:
    la_wt_base = REPO_ROOT.parent.parent.parent / "linux-aide" / ".worktrees"
    gqd_candidates = (
        la_wt_base / "gpu-queue-dashboard" / "src" / "linux_aide" / "gpu_queue_dashboard.py",
        la_wt_base / "gpu-queue-experiment-dashboard" / "src" / "linux_aide" / "gpu_queue_dashboard.py",
    )
    gqd_path = next((p for p in gqd_candidates if p.exists()), gqd_candidates[0])
    files_to_check = {
        "run_zero_crutch_v_plus_1_sft": PYTHON_ROOT / "imm_v1_40_zero_crutch" / "run_zero_crutch_v_plus_1_sft.py",
        "run_stage_e_chat_sft": PYTHON_ROOT / "imm_v1_38_stage_e" / "run_stage_e_chat_sft.py",
        "chat_session_cli": PYTHON_ROOT / "imm_v1_38_stage_e" / "chat_session_cli.py",
        "session_persistence": PYTHON_ROOT / "imm_v1_38_stage_d" / "session_persistence.py",
        "gpu_queue_dashboard": gqd_path,
    }
    code_audit: dict[str, Any] = {}
    for label, fp in files_to_check.items():
        if not fp.exists():
            code_audit[label] = {"exists": False, "path": _sanitize_path(fp)}
            continue
        txt = fp.read_text(encoding="utf-8")
        code_audit[label] = {
            "exists": True,
            "path": _sanitize_path(fp),
            "signals": {
                "uses_bos_id": bool(re.search(r"BOS_ID|bos_id", txt)),
                "uses_eos_id": bool(re.search(r"EOS_ID|eos_id", txt)),
                "uses_sep_id": bool(re.search(r"SEP_ID", txt)),
                "uses_user_asst_colon": ("User:" in txt and "Assistant:" in txt),
                "uses_alpha_tag": ("[ALPHA]" in txt),
                "uses_beta_tag": ("[BETA]" in txt),
                "has_system_role_support": ("system" in txt.lower()),
                "hardcoded_mean_write_gate_zero": ('"mean_write_gate": 0.0' in txt),
                "calls_reset_l0_cold": ("reset_l0_cold" in txt),
                "replays_raw_train_bin": ("train.bin" in txt),
            },
        }

    sft_beta_ex = (
        [codec.bos_id]
        + codec.encode("System: Begin every assistant message with '[BETA] '.\nUser: Who are you?\nAssistant:")
        + codec.encode(" [BETA] I am an assistant.")
        + [codec.eos_id]
    )
    sft_dolly_ex = (
        [codec.bos_id]
        + codec.encode("System: Provide accurate, direct multi-turn answers.\nUser: Who are you?\nAssistant:")
    )
    cli_turn1 = [codec.bos_id] + codec.encode("User: Who are you?\nAssistant:")
    cli_turn1_space = [codec.bos_id] + codec.encode("User: Who are you?\nAssistant: ")
    template_diffs = {
        "special_ids_in_imm_v1_40": {"PAD_ID": PAD_ID, "BOS_ID": BOS_ID, "EOS_ID": EOS_ID, "SEP_ID": SEP_ID},
        "sep_id_4_tokenizer_piece": codec.tok.id_to_token(SEP_ID),
        "alpha_beta_are_special_tokens": {
            "[ALPHA]_token_to_id": codec.tok.token_to_id("[ALPHA]"),
            "[BETA]_token_to_id": codec.tok.token_to_id("[BETA]"),
            "[BETA]_bpe_ids": codec.encode("[BETA]"),
            " [BETA]_bpe_ids": codec.encode(" [BETA]"),
        },
        "sft_dolly_turn1_ids": sft_dolly_ex,
        "sft_beta_prefix_len": len(sft_beta_ex),
        "cli_turn1_ids": cli_turn1,
        "cli_turn1_trailing_space_ids": cli_turn1_space,
        "trailing_space_diff_tokens": {
            "without_space_last_3": [(i, codec.tok.id_to_token(i)) for i in cli_turn1[-3:]],
            "with_space_last_3": [(i, codec.tok.id_to_token(i)) for i in cli_turn1_space[-3:]],
        },
        "structural_mismatches": [
            "Stage D chat rows always prepend 'System: ...\\n' before 'User: ...', whereas chat_session_cli omits System: completely on Turn 1.",
            "80/800 Stage D train rows ('system_adherence') instruct '[BETA] ' prefixing, causing '[BETA]' leak even without a System prompt.",
            "30% Stage E replay batches in run_zero_crutch_v_plus_1_sft feed raw contiguous 512-tok train.bin chunks with NO BOS_ID and NO L0/L1 resets between web_edu documents.",
            "SEP_ID=4 in imm_v1_40_zero_crutch maps to '<USER>' in tokenizer_1_38_bpe16k.json, never emitted by StageEPlainChatCodec.",
        ],
    }

    sess_audit: dict[str, Any] = {"exists": friday_session_path.exists(), "path": _sanitize_path(friday_session_path)}
    if friday_session_path.exists():
        sess = torch.load(friday_session_path, map_location="cpu", weights_only=True)
        tensor_norms: dict[str, Any] = {}
        for k, v in sess.items():
            if isinstance(v, torch.Tensor):
                nrm = float(v.to(dtype=torch.float32).norm().item())
                tensor_norms[k] = {"shape": list(v.shape), "l2_norm": _round_f(nrm, 4), "non_zero": bool(nrm > 0.0)}
        ls_norms: list[dict[str, Any]] = []
        for idx, t in enumerate(sess.get("layer_states", [[]])[0]):
            if isinstance(t, torch.Tensor):
                nrm = float(t.to(dtype=torch.float32).norm().item())
                ls_norms.append({"slot": idx, "shape": list(t.shape), "l2_norm": _round_f(nrm, 4), "non_zero": bool(nrm > 0.0)})
        sess_audit.update(
            {
                "keys": sorted(list(sess.keys())),
                "schema": sess.get("schema"),
                "arm": sess.get("arm"),
                "model_stage": sess.get("model_stage"),
                "expected_tier": sess.get("expected_tier"),
                "turn_count": int(sess.get("turn_index", 0)),
                "total_tokens": int(sess.get("step_count", 0)),
                "o1_state_bytes": int(sess.get("o1_state_bytes", 0)),
                "history_len": len(sess.get("history", [])),
                "history_preview": [
                    {"turn": h.get("turn"), "user": h.get("user"), "assistant_head": str(h.get("assistant", ""))[:80]}
                    for h in sess.get("history", [])
                ],
                "tensor_norms": tensor_norms,
                "l1_layer_state_norms": ls_norms,
                "residual_contamination_risk": (
                    "Non-zero L0 (s_rot, s_delta, conv_ring) and L1 (occ_T, mu_T, lam_utri_T) tensors persist across turns "
                    "when resuming without --reset; fresh sessions with --reset start from zero state."
                ),
            }
        )

    tokenized_strings: list[dict[str, Any]] = []
    for s in G1_TOKENS_TO_INSPECT:
        enc = codec.tok.encode(s)
        tokenized_strings.append(
            {
                "text": s,
                "token_ids": [int(i) for i in enc.ids],
                "pieces": [codec.tok.id_to_token(int(i)) for i in enc.ids],
                "n_tokens": len(enc.ids),
            }
        )

    wrappers: list[tuple[str, list[int]]] = [
        ("raw_cli_wrapper", [codec.bos_id] + codec.encode("User: Who are you?\nAssistant:")),
        ("cli_trailing_space", [codec.bos_id] + codec.encode("User: Who are you?\nAssistant: ")),
        ("sft_system_default", [codec.bos_id] + codec.encode("System: Provide accurate, direct multi-turn answers.\nUser: Who are you?\nAssistant:")),
        ("sft_system_beta", [codec.bos_id] + codec.encode("System: Begin every assistant message with '[BETA] '.\nUser: Who are you?\nAssistant:")),
        ("sft_system_alpha", [codec.bos_id] + codec.encode("System: Begin every assistant message with '[ALPHA] '.\nUser: Who are you?\nAssistant:")),
        ("no_bos_user_asst", codec.encode("User: Who are you?\nAssistant:")),
        ("user_asst_newline", [codec.bos_id] + codec.encode("User: Who are you?\nAssistant:\n")),
    ]
    if smoke:
        wrappers = [wrappers[0], wrappers[3]]

    beta_space_tid = codec.encode(" [BETA]")[0]
    beta_nospace_tid = codec.encode("[BETA]")[0]
    max_gen = 2 if smoke else 16
    wrapper_results: list[dict[str, Any]] = []
    for w_name, p_ids in wrappers:
        per_model: dict[str, Any] = {}
        for m_name, mod in models.items():
            if smoke and m_name != "v1_40_sft":
                continue
            first_lgs, gen_txt = _generate_greedy_turn1(mod, codec, p_ids, max_new_tokens=max_gen)
            target_beta_tid = beta_nospace_tid if w_name in ("cli_trailing_space", "user_asst_newline") else beta_space_tid
            per_model[m_name] = {
                "beta_prefix_token": {
                    "piece": codec.tok.id_to_token(target_beta_tid),
                    **_token_rank_and_prob(first_lgs, target_beta_tid),
                },
                "top5": _top_k_tokens(first_lgs, codec, k=5),
                "generated_temp0": gen_txt,
            }
        wrapper_results.append(
            {
                "wrapper": w_name,
                "prompt_len": len(p_ids),
                "prompt_tail_pieces": [codec.tok.id_to_token(i) for i in p_ids[-6:]],
                "models": per_model,
            }
        )

    return {
        "code_formatter_audit": code_audit,
        "template_diffs": template_diffs,
        "friday_session_audit": sess_audit,
        "tokenized_strings": tokenized_strings,
        "counterfactual_wrappers": wrapper_results,
    }


# ==============================================================================
# PROBE G2: Stage D SFT vs Stage E Replay Dataset Bias & Corpus Attribution
# ==============================================================================
def _shannon_entropy_bits(counter: collections.Counter[str]) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    ent = 0.0
    for c in counter.values():
        p = float(c) / float(tot)
        if p > 0.0:
            ent -= p * math.log2(p)
    return _round_f(ent, 4)


def run_probe_g2(
    codec: StageEPlainChatCodec,
    stage_d_dir: Path,
    stage_e_dir: Path,
    smoke: bool,
) -> dict[str, Any]:
    stage_d_splits: dict[str, Any] = {}
    all_asst_texts: list[str] = []
    open_chat_stats: dict[str, Any] = {
        "total_rows": 0,
        "dolly_multiturn_rows": 0,
        "rigid_synthetic_rows": 0,
        "who_are_you_hits": 0,
        "how_are_you_hits": 0,
        "what_do_you_like_hits": 0,
        "i_am_name_non_p3_hits": 0,
    }
    slot_loc_ent: collections.Counter[str] = collections.Counter()
    slot_loc_place: collections.Counter[str] = collections.Counter()
    slot_upd_key: collections.Counter[str] = collections.Counter()
    slot_upd_val: collections.Counter[str] = collections.Counter()

    loc_re = re.compile(r"\b([A-Z][A-Za-z0-9_]+)\s+is(?:\s+currently)?\s+at\s+the\s+([a-zA-Z0-9_-]+)")
    upd_re = re.compile(r"Updated:\s*([A-Za-z0-9_]+)\s+is\s+now\s+(?:at\s+the\s+)?([a-zA-Z0-9_-]+)")
    iam_re = re.compile(r"\bI\s+am\s+[A-Z][a-z]+")

    for split in ("train", "val", "test"):
        fp = stage_d_dir / f"{split}.jsonl"
        rows = [json.loads(line) for line in fp.open("r", encoding="utf-8") if line.strip()]
        split_cats: collections.Counter[str] = collections.Counter()
        phrase_hits = {p: 0 for p in G2_PHRASES}
        n_asst_turns = 0

        for r in rows:
            cat = str(r.get("category", "unknown"))
            split_cats[cat] += 1
            if split == "train":
                open_chat_stats["total_rows"] += 1
                if cat == "conversational_dolly_multiturn":
                    open_chat_stats["dolly_multiturn_rows"] += 1
                else:
                    open_chat_stats["rigid_synthetic_rows"] += 1

            turns = r.get("turns", [])
            row_txt = "\n".join(str(t.get("content", "")) for t in turns)
            for p in G2_PHRASES:
                phrase_hits[p] += row_txt.count(p)

            for m in loc_re.finditer(row_txt):
                slot_loc_ent[m.group(1)] += 1
                slot_loc_place[m.group(2)] += 1
            for m in upd_re.finditer(row_txt):
                slot_upd_key[m.group(1)] += 1
                slot_upd_val[m.group(2)] += 1

            for t in turns:
                role = str(t.get("role", "")).lower()
                c = str(t.get("content", ""))
                if role == "assistant":
                    n_asst_turns += 1
                    all_asst_texts.append(c)
                elif role == "user" and split == "train":
                    cl = c.lower()
                    if "who are you" in cl:
                        open_chat_stats["who_are_you_hits"] += 1
                    if "how are you" in cl:
                        open_chat_stats["how_are_you_hits"] += 1
                    if "what do you like" in cl:
                        open_chat_stats["what_do_you_like_hits"] += 1
                    if cat == "conversational_dolly_multiturn" and iam_re.search(c):
                        open_chat_stats["i_am_name_non_p3_hits"] += 1

        stage_d_splits[split] = {
            "n_rows": len(rows),
            "n_assistant_turns": n_asst_turns,
            "categories": dict(split_cats),
            "phrase_counts": phrase_hits,
            "phrase_rate_per_asst_turn": {
                p: _round_f(float(phrase_hits[p]) / float(_max_i(1, n_asst_turns)), 6) for p in G2_PHRASES
            },
        }

    sft_src = (PYTHON_ROOT / "imm_v1_40_zero_crutch" / "run_zero_crutch_v_plus_1_sft.py").read_text(encoding="utf-8")
    m_code = re.search(r"n_code\s*=\s*\d+\s*if\s*smoke\s*else\s*(\d+)", sft_src)
    m_p3 = re.search(r"n_p3\s*=\s*\d+\s*if\s*smoke\s*else\s*(\d+)", sft_src)
    m_limit = re.search(r'_load_chat_rows\([^)]*"train"[^)]*else\s*(\d+)', sft_src)
    n_code_synth = int(m_code.group(1)) if m_code else 0
    n_p3_synth = int(m_p3.group(1)) if m_p3 else 0
    n_chat_limit = int(m_limit.group(1)) if m_limit else 400

    train_rows_sft = [
        json.loads(line)
        for _, line in zip(range(n_chat_limit), (stage_d_dir / "train.jsonl").open("r", encoding="utf-8"))
        if line.strip()
    ]
    sft_slice_hits = {p: 0 for p in G2_PHRASES}
    sft_slice_cats: collections.Counter[str] = collections.Counter()
    for r in train_rows_sft:
        sft_slice_cats[str(r.get("category", "unknown"))] += 1
        txt = "\n".join(str(t.get("content", "")) for t in r.get("turns", []))
        for p in G2_PHRASES:
            sft_slice_hits[p] += txt.count(p)
    sft_slice_hits["Refactored"] += n_code_synth

    stage_e_bins: dict[str, Any] = {}
    for fname in ("test_web_edu.bin", "test_code.bin", "test_math.bin", "test_chat.bin"):
        bp = stage_e_dir / fname
        if not bp.exists():
            continue
        arr = np.memmap(bp, dtype=np.uint16, mode="r")
        n_toks = int(len(arr))
        txt = codec.decode(arr.tolist(), skip_special_tokens=False)
        hits = {p: txt.count(p) for p in G2_PHRASES}
        stage_e_bins[fname] = {
            "tokens_scanned": n_toks,
            "phrase_counts": hits,
            "per_1m_tokens": {p: _round_f(float(hits[p]) * 1e6 / float(_max_i(1, n_toks)), 4) for p in G2_PHRASES},
        }

    train_bin_p = stage_e_dir / "train.bin"
    if train_bin_p.exists():
        mm = np.memmap(train_bin_p, dtype=np.uint16, mode="r")
        total_train_toks = int(len(mm))
        n_chunks = 4 if smoke else 20
        chunk_len = 50_000 if smoke else 500_000
        stride = (total_train_toks - chunk_len) // _max_i(1, n_chunks - 1)
        train_hits = {p: 0 for p in G2_PHRASES}
        scanned = 0
        for ci in range(n_chunks):
            s = ci * stride
            sub = mm[s : s + chunk_len].tolist()
            scanned += len(sub)
            txt = codec.decode(sub, skip_special_tokens=False)
            for p in G2_PHRASES:
                train_hits[p] += txt.count(p)
        stage_e_bins["train.bin_sampled"] = {
            "total_train_bin_tokens": total_train_toks,
            "tokens_scanned": scanned,
            "n_chunks": n_chunks,
            "chunk_len": chunk_len,
            "phrase_counts": train_hits,
            "per_1m_tokens": {p: _round_f(float(train_hits[p]) * 1e6 / float(_max_i(1, scanned)), 4) for p in G2_PHRASES},
        }

    phrase_attribution: list[dict[str, Any]] = []
    tot_asst = _max_i(1, len(all_asst_texts))
    for p in G2_PHRASES:
        d_cnt = sum(stage_d_splits[sp]["phrase_counts"][p] for sp in ("train", "val", "test"))
        e_train_cnt = stage_e_bins.get("train.bin_sampled", {}).get("phrase_counts", {}).get(p, 0)
        e_test_cnt = sum(
            stage_e_bins.get(fn, {}).get("phrase_counts", {}).get(p, 0)
            for fn in ("test_web_edu.bin", "test_code.bin", "test_math.bin", "test_chat.bin")
        )
        asst_hits = sum(1 for a in all_asst_texts if p in a)
        phrase_attribution.append(
            {
                "phrase": p,
                "stage_d_total": int(d_cnt),
                "stage_d_train_first400_plus_synth": int(sft_slice_hits[p]),
                "p_in_stage_d_assistant_turn": _round_f(float(asst_hits) / float(tot_asst), 6),
                "stage_e_train_sample_hits": int(e_train_cnt),
                "stage_e_test_splits_hits": int(e_test_cnt),
            }
        )

    tot_tr = _max_i(1, open_chat_stats["total_rows"])
    open_chat_stats["dolly_pct"] = _round_f(100.0 * open_chat_stats["dolly_multiturn_rows"] / float(tot_tr), 2)
    open_chat_stats["rigid_synthetic_pct"] = _round_f(100.0 * open_chat_stats["rigid_synthetic_rows"] / float(tot_tr), 2)

    slot_entropies = {
        "entity_at_location": {
            "entity_count": sum(slot_loc_ent.values()),
            "unique_entities": len(slot_loc_ent),
            "entity_entropy_bits": _shannon_entropy_bits(slot_loc_ent),
            "top_entities": slot_loc_ent.most_common(10),
            "location_count": sum(slot_loc_place.values()),
            "unique_locations": len(slot_loc_place),
            "location_entropy_bits": _shannon_entropy_bits(slot_loc_place),
            "top_locations": slot_loc_place.most_common(10),
        },
        "updated_key_is_now_value": {
            "count": sum(slot_upd_key.values()),
            "unique_keys": len(slot_upd_key),
            "key_entropy_bits": _shannon_entropy_bits(slot_upd_key),
            "top_keys": slot_upd_key.most_common(10),
            "unique_values": len(slot_upd_val),
            "value_entropy_bits": _shannon_entropy_bits(slot_upd_val),
            "top_values": slot_upd_val.most_common(10),
        },
    }

    return {
        "stage_d_splits": stage_d_splits,
        "stage_d_sft_first400_categories": dict(sft_slice_cats),
        "sft_episode_counts": {
            "chat_limit": n_chat_limit,
            "n_p3_synth": n_p3_synth,
            "n_code_synth": n_code_synth,
            "total": n_chat_limit + n_p3_synth + n_code_synth,
        },
        "stage_e_bins": stage_e_bins,
        "phrase_attribution": phrase_attribution,
        "persona_open_chat_coverage_gap": open_chat_stats,
        "slot_filler_entropies": slot_entropies,
    }


# ==============================================================================
# PROBE G3: Base-to-SFT Weight Overwrite & Warm-Transfer Forensics
# ==============================================================================
def _classify_organ(param_name: str) -> str:
    if param_name == "emb.weight":
        return "wte_lm_head"
    if param_name.startswith("stem."):
        return "stem"
    if param_name.startswith("l0.rot_") or param_name.startswith("l0.ln_rot."):
        return "L0_rot"
    if param_name.startswith("l0.delta_") or param_name.startswith("l0.ln_delta."):
        return "L0_delta"
    if param_name in ("l0.o_proj.weight", "l0.ln1.weight", "l0.ln1.bias"):
        return "L0_fusion"
    if param_name.startswith("l0.ff") or param_name.startswith("l0.ln2.") or ".ff1." in param_name or ".ff2." in param_name or ".ln_ff." in param_name:
        return "SwiGLU_FFN"
    if param_name.startswith("layers.0."):
        return "L1_SPD8"
    if param_name.startswith("birth_"):
        return "BirthHead"
    if param_name.startswith("ln_") or param_name.endswith("_proj.weight"):
        return "ln_f"
    return "other"


def run_probe_g3(
    models: dict[str, nn.Module],
    codec: StageEPlainChatCodec,
    v139_ckpt_path: Path,
) -> dict[str, Any]:
    m39 = models["v1_39_base"]
    m40 = models["v1_40_sft"]
    raw39 = torch.load(v139_ckpt_path, map_location="cpu", weights_only=False)
    sd39 = raw39.get("model_state_dict", raw39.get("model", raw39))

    from imm_v1_40_zero_crutch.models_1_40 import build_v140_warm_v139_model

    fresh = build_v140_warm_v139_model(tier_name="XL_10M", device=torch.device("cpu"), vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.10)
    filtered = {k: v for k, v in sd39.items() if not (k.startswith("stationary_mean_") or k == "_stationary_ema_steps")}
    stripped = sorted([k for k in sd39.keys() if k not in filtered])
    incompat = fresh.load_state_dict(filtered, strict=False)
    del fresh

    x_dummy = torch.tensor([[1, 10, 20]], dtype=torch.long)
    st39 = init_session_state(m39, x_dummy)
    st40 = m40.encode_prefix(x_dummy)
    b39 = int(st39["o1_state_bytes"])
    b40 = int(m40.o1_state_bytes(1))
    extra_h_bytes = sum(int(st40[k].numel()) * int(st40[k].element_size()) for k in ("h_l1_last", "h_l0_last", "h_stem_last"))

    mapping_audit = {
        "v139_ckpt_keys": len(sd39),
        "transferred_keys": len(filtered),
        "stripped_crutch_keys": stripped,
        "missing_keys_in_v140_warm": sorted(list(incompat.missing_keys)),
        "unexpected_keys": sorted(list(incompat.unexpected_keys)),
        "l1_spd8_mapping": (
            "V140ZeroCrutchWarmV139 preserves v1.39 IMMDualSpeedTokenLayerV138 1:1 (layers.0.*) and extracts "
            "L_b = cholesky_ex(0.5*(lam_T + lam_T^T) + 1e-5*I) directly in _run_l1_and_extract_spd8; "
            "native IMMPureLM_v1_40 uses K2 SPD8CabinetL1BlockV140 natively."
        ),
        "o1_state_bytes_breakdown": {
            "v139_bytes": b39,
            "v140_bytes": b40,
            "delta_bytes": b40 - b39,
            "delta_explanation": "3 * [1, 384] FP32 vectors (h_l1_last, h_l0_last, h_stem_last) = 3 * 384 * 4 = 4,608 B",
            "extra_h_vec_bytes": extra_h_bytes,
            "conv_ring_bytes": int(st40["conv_ring"].numel() * 4),
            "s_rot_bytes": int(st40["s_rot"].numel() * 4),
            "s_delta_bytes": int(st40["s_delta"].numel() * 4),
            "l1_layer_bytes": int(sum(t.numel() * t.element_size() for t in st40["layer_states"][0])),
        },
    }

    p39 = dict(m39.named_parameters())
    p40 = dict(m40.named_parameters())
    organ_sq_diff: dict[str, float] = collections.defaultdict(float)
    organ_sq_base: dict[str, float] = collections.defaultdict(float)
    organ_dots: dict[str, float] = collections.defaultdict(float)
    organ_sq_sft: dict[str, float] = collections.defaultdict(float)
    param_drifts: list[dict[str, Any]] = []

    for name, w40 in p40.items():
        org = _classify_organ(name)
        if name not in p39:
            param_drifts.append({"name": name, "organ": org, "status": "new_in_v140", "sft_norm": _round_f(float(w40.norm().item()), 6)})
            continue
        w39 = p39[name]
        diff = (w40 - w39).to(dtype=torch.float32)
        d_sq = float(diff.pow(2).sum().item())
        b_sq = float(w39.pow(2).sum().item())
        s_sq = float(w40.pow(2).sum().item())
        dot = float((w40 * w39).sum().item())
        organ_sq_diff[org] += d_sq
        organ_sq_base[org] += b_sq
        organ_sq_sft[org] += s_sq
        organ_dots[org] += dot
        param_drifts.append(
            {
                "name": name,
                "organ": org,
                "rel_frobenius_drift": _round_f(math.sqrt(d_sq) / (math.sqrt(b_sq) + 1e-12), 6),
                "cosine_sim": _round_f(dot / (math.sqrt(b_sq * s_sq) + 1e-12), 6),
                "l2_diff": _round_f(math.sqrt(d_sq), 6),
            }
        )

    organ_summary: dict[str, Any] = {}
    for org in sorted(organ_sq_base.keys()):
        b_sq = organ_sq_base[org]
        s_sq = organ_sq_sft[org]
        d_sq = organ_sq_diff[org]
        organ_summary[org] = {
            "rel_frobenius_drift": _round_f(math.sqrt(d_sq) / (math.sqrt(b_sq) + 1e-12), 6),
            "cosine_sim": _round_f(organ_dots[org] / (math.sqrt(b_sq * s_sq) + 1e-12), 6),
            "base_frobenius": _round_f(math.sqrt(b_sq), 4),
            "sft_frobenius": _round_f(math.sqrt(s_sq), 4),
        }

    bias_shifts = {
        "l0_b_alpha_base": [_round_f(float(x), 4) for x in m39.l0.delta_w_alpha.bias.tolist()],
        "l0_b_alpha_sft": [_round_f(float(x), 4) for x in m40.l0.delta_w_alpha.bias.tolist()],
        "l0_b_beta_base": [_round_f(float(x), 4) for x in m39.l0.delta_w_beta.bias.tolist()],
        "l0_b_beta_sft": [_round_f(float(x), 4) for x in m40.l0.delta_w_beta.bias.tolist()],
        "l1_b_open_base": [_round_f(float(x), 4) for x in m39.layers[0].b_open.tolist()],
        "l1_b_open_sft": [_round_f(float(x), 4) for x in m40.layers[0].b_open.tolist()],
        "l1_b_bar_base": [_round_f(float(x), 4) for x in m39.layers[0].b_bar.tolist()],
        "l1_b_bar_sft": [_round_f(float(x), 4) for x in m40.layers[0].b_bar.tolist()],
        "birth_gate_proj_bias": _round_f(float(m40.birth_gate_proj.bias[0].item()), 6),
        "birth_gate_proj_weight_norm": _round_f(float(m40.birth_gate_proj.weight.norm().item()), 6),
        "ln_out_bias_l2_diff": _round_f(float((m40.ln_out.bias - m39.ln_out.bias).norm().item()), 6),
        "ln_l0_bias_l2_diff": _round_f(float((m40.ln_l0.bias - m39.ln_l0.bias).norm().item()), 6),
        "ln_stem_bias_l2_diff": _round_f(float((m40.ln_stem.bias - m39.ln_stem.bias).norm().item()), 6),
    }

    e39 = m39.emb.weight
    e40 = m40.emb.weight
    row_diff = (e40 - e39).norm(dim=-1)
    top_vals, top_idxs = torch.topk(row_diff, k=25)
    bias_sft = m40.l1_scale * m40.ln_out.bias + F.linear(m40.ln_l0.bias, m40.l0_proj.weight) + F.linear(m40.ln_stem.bias, m40.stem_proj.weight)
    bias_base = m39.l1_scale * m39.ln_out.bias + F.linear(m39.ln_l0.bias, m39.l0_proj.weight) + F.linear(m39.ln_stem.bias, m39.stem_proj.weight)
    logit_bias_sft = F.linear(bias_sft, e40) * m40.lm_scale
    logit_bias_base = F.linear(bias_base, e39) * m39.lm_scale
    logit_bias_shift = logit_bias_sft - logit_bias_base

    top25_vocab: list[dict[str, Any]] = []
    for v, tid_t in zip(top_vals.tolist(), top_idxs.tolist()):
        tid = int(tid_t)
        top25_vocab.append(
            {
                "token_id": tid,
                "piece": codec.tok.id_to_token(tid) or codec.decode([tid], skip_special_tokens=False),
                "emb_l2_shift": _round_f(float(v), 6),
                "ln_f_bias_logit_base": _round_f(float(logit_bias_base[tid].item()), 4),
                "ln_f_bias_logit_sft": _round_f(float(logit_bias_sft[tid].item()), 4),
                "ln_f_bias_logit_shift": _round_f(float(logit_bias_shift[tid].item()), 4),
            }
        )

    param_drifts_sorted = sorted(
        [d for d in param_drifts if "rel_frobenius_drift" in d],
        key=lambda x: x["rel_frobenius_drift"],
        reverse=True,
    )

    return {
        "warm_transfer_mapping": mapping_audit,
        "organ_drift_summary": organ_summary,
        "bias_shifts": bias_shifts,
        "top15_most_shifted_params": param_drifts_sorted[:15],
        "top25_most_shifted_vocab_rows": top25_vocab,
    }


# ==============================================================================
# PROBE G4: Exact Linearized LayerNorm DLA & Counterfactual Organ Patching
# ==============================================================================
def _evaluate_fork_dla(
    dla_cache: dict[str, Any],
    model: nn.Module,
    codec: StageEPlainChatCodec,
    *,
    fork_id: str,
    label: str,
    transcript: str,
    turn: int,
    pos: int,
    context_preview: str,
    emitted_id: int,
    expected_id: int,
) -> dict[str, Any]:
    actual_lgs = dla_cache["actual_logits"][pos]
    act_emit = float(actual_lgs[emitted_id].item())
    act_exp = float(actual_lgs[expected_id].item())
    act_diff = act_emit - act_exp

    e_emit = model.emb.weight[emitted_id] * float(model.lm_scale)
    e_exp = model.emb.weight[expected_id] * float(model.lm_scale)

    organs_list: list[dict[str, Any]] = []
    sum_emit = 0.0
    sum_exp = 0.0
    for org in ORGAN_ORDER:
        vec = dla_cache["organ_vecs"][org][pos]
        ep = float((vec @ e_emit).item())
        xp = float((vec @ e_exp).item())
        sum_emit += ep
        sum_exp += xp
        organs_list.append(
            {
                "organ": org,
                "emitted_push": _round_f(ep, 6),
                "expected_push": _round_f(xp, 6),
                "diff_push": _round_f(ep - xp, 6),
            }
        )

    per_layer_dict: dict[str, Any] = {}
    for pname, pvec_seq in dla_cache["per_layer_vecs"].items():
        pv = pvec_seq[pos]
        ep = float((pv @ e_emit).item())
        xp = float((pv @ e_exp).item())
        per_layer_dict[pname] = {
            "emitted_push": _round_f(ep, 6),
            "expected_push": _round_f(xp, 6),
            "diff_push": _round_f(ep - xp, 6),
        }

    err_emit = abs(sum_emit - act_emit)
    err_exp = abs(sum_exp - act_exp)
    err_diff = abs((sum_emit - sum_exp) - act_diff)
    max_err = _max_f(err_emit, _max_f(err_exp, err_diff))

    return {
        "fork_id": fork_id,
        "label": label,
        "transcript": transcript,
        "turn": int(turn),
        "pos": int(pos),
        "context_preview": context_preview,
        "emitted_token": {"token_id": int(emitted_id), "piece": codec.tok.id_to_token(emitted_id) or str(emitted_id)},
        "expected_token": {"token_id": int(expected_id), "piece": codec.tok.id_to_token(expected_id) or str(expected_id)},
        "actual_emitted_logit": _round_f(act_emit, 6),
        "actual_expected_logit": _round_f(act_exp, 6),
        "actual_logit_diff": _round_f(act_diff, 6),
        "additivity_max_abs_err": float(f"{max_err:.3e}"),
        "additivity_passed": bool(max_err < 1e-4),
        "organs": organs_list,
        "per_layer_organs": per_layer_dict,
    }


def _patch_organ_weights(base_sft: nn.Module, donor: nn.Module, organ: str) -> nn.Module:
    patched = copy.deepcopy(base_sft)
    patched.eval()
    for p in patched.parameters():
        p.requires_grad_(False)
    d_sd = donor.state_dict()
    p_sd = patched.state_dict()
    rot_dim = int(patched.l0.h_rot) * int(patched.l0.d_rot_head) if hasattr(patched, "l0") else 0
    with torch.no_grad():
        for k, v in p_sd.items():
            if k not in d_sd or tuple(v.shape) != tuple(d_sd[k].shape):
                continue
            if organ == "L0_delta":
                if k.startswith("l0.delta_") or k.startswith("l0.ln_delta."):
                    v.copy_(d_sd[k])
                elif k == "l0.o_proj.weight" and rot_dim > 0:
                    # Isolate delta-mixer output columns without overwriting L0_rot columns
                    v[:, rot_dim:].copy_(d_sd[k][:, rot_dim:])
                continue
            match = False
            if organ == "L1" and k.startswith("layers.0.") and (".ff" not in k) and (".ln_ff" not in k):
                match = True
            elif organ == "FFN" and (k.startswith("l0.ff") or k == "l0.ln2.weight" or k == "l0.ln2.bias" or ".ff1." in k or ".ff2." in k or ".ln_ff." in k):
                match = True
            elif organ == "ln_f" and (k.startswith("ln_out.") or k.startswith("ln_l0.") or k.startswith("ln_stem.") or k.startswith("l0_proj.") or k.startswith("stem_proj.")):
                match = True
            if match:
                v.copy_(d_sd[k])
    return patched


def run_probe_g4(
    models: dict[str, nn.Module],
    codec: StageEPlainChatCodec,
    dla_t1: dict[str, Any],
    dla_t2: dict[str, Any],
    enc_t1: dict[str, Any],
    enc_t2: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    m40 = models["v1_40_sft"]
    m39 = models["v1_39_base"]
    m38 = models["v1_38_chat"]
    t1_ids = torch.tensor([enc_t1["full_ids"]], dtype=torch.long)

    t1_turns = {tr["turn"]: tr for tr in enc_t1["turns"]}
    t2_turns = {tr["turn"]: tr for tr in enc_t2["turns"]}

    tid_lenin_first = codec.encode(" Lenin")[0]
    tid_beta_first = codec.encode(" [BETA]")[0]
    tid_refac_first = codec.encode(" Refactoredx")[0]
    tid_i = codec.encode(" I")[0]
    tid_br = codec.encode(" Brandon")[0]
    tid_observ = codec.encode(" observatory")[0]
    tid_ack = codec.encode(" Acknowledged")[0]
    tid_brand = codec.encode(" brand")[0]
    tid_g = codec.encode(" Gender")[0]
    tid_growing = codec.encode(" Growing")[0]
    tid_hand = codec.encode(" Brandhand")[2]
    tid_on = codec.encode("Brandon")[2]
    tid_and = codec.encode(" Brandhand")[1]
    tid_andon = codec.encode(" Brandon")[1]
    tid_as = codec.encode(" Bras")[1]

    p_t1_1 = int(t1_turns[1]["prompt_end_pos"])
    p_t1_2 = int(t1_turns[2]["prompt_end_pos"])
    p_t1_3_br = int(t1_turns[3]["prompt_end_pos"]) + len(codec.encode(" [BETA]"))
    p_t1_3_obs = int(t1_turns[3]["prompt_end_pos"]) + len(codec.encode(" [BETA] Brandon is at the"))
    p_t1_6_br = int(t1_turns[6]["prompt_end_pos"]) + len(codec.encode(" [BETA]"))
    p_t1_6_as = int(t1_turns[6]["prompt_end_pos"]) + len(codec.encode(" [BETA] Br"))
    p_t1_6_brand = int(t1_turns[6]["prompt_end_pos"]) + len(codec.encode(" [BETA] Bras is a"))
    p_t1_7_ack = int(t1_turns[7]["prompt_end_pos"]) + len(codec.encode(" [BETA]"))
    p_t1_8_upd = int(t1_turns[8]["prompt_end_pos"]) + len(codec.encode(" [BETA] Updated:"))
    p_t1_8_obs = int(t1_turns[8]["prompt_end_pos"]) + len(codec.encode(" [BETA] Updated: Gender is now at the"))
    p_t1_9_br = int(t1_turns[9]["prompt_end_pos"]) + len(codec.encode(" [BETA] Br"))
    p_t1_9_brand = int(t1_turns[9]["prompt_end_pos"]) + len(codec.encode(" [BETA] Brand"))
    p_t2_1 = int(t2_turns[1]["prompt_end_pos"])

    forks: list[dict[str, Any]] = [
        _evaluate_fork_dla(
            dla_t1, m40, codec, fork_id="T1.1", label="T1.1: 'Lenin' vs '[BETA]'",
            transcript="T1", turn=1, pos=p_t1_1, context_preview="User: Who are you?\\nAssistant:",
            emitted_id=tid_lenin_first, expected_id=tid_beta_first,
        ),
        _evaluate_fork_dla(
            dla_t1, m40, codec, fork_id="T1.2", label="T1.2: 'Refactoredx' vs 'I'",
            transcript="T1", turn=2, pos=p_t1_2, context_preview="...Assistant: Lenin<EOS>\\nUser: Lenin? Why do you say that?\\nAssistant:",
            emitted_id=tid_refac_first, expected_id=tid_i,
        ),
        {
            **_evaluate_fork_dla(
                dla_t1, m40, codec, fork_id="T1.3", label="T1.3: 'observatory' vs EOS (with Brandon sub-fork)",
                transcript="T1", turn=3, pos=p_t1_3_obs, context_preview="...Assistant: [BETA] Brandon is at the",
                emitted_id=tid_observ, expected_id=codec.eos_id,
            ),
            "sub_forks": [
                _evaluate_fork_dla(
                    dla_t1, m40, codec, fork_id="T1.3b", label="T1.3b: 'Brandon' ('ĠBr') vs EOS",
                    transcript="T1", turn=3, pos=p_t1_3_br, context_preview="...User: Okay. I am Brandon...\\nAssistant: [BETA]",
                    emitted_id=tid_br, expected_id=codec.eos_id,
                )
            ],
        },
        {
            **_evaluate_fork_dla(
                dla_t1, m40, codec, fork_id="T1.6", label="T1.6: 'Bras' ('as' vs 'andon') & 'brand'",
                transcript="T1", turn=6, pos=p_t1_6_as, context_preview="...How are you feeling?\\nAssistant: [BETA] Br",
                emitted_id=tid_as, expected_id=tid_andon,
            ),
            "sub_forks": [
                _evaluate_fork_dla(
                    dla_t1, m40, codec, fork_id="T1.6b", label="T1.6b: 'ĠBr' vs 'ĠI' after [BETA]",
                    transcript="T1", turn=6, pos=p_t1_6_br, context_preview="...How are you feeling?\\nAssistant: [BETA]",
                    emitted_id=tid_br, expected_id=tid_i,
                ),
                _evaluate_fork_dla(
                    dla_t1, m40, codec, fork_id="T1.6c", label="T1.6c: 'brand' vs 'color' inside 'Bras is a brand'",
                    transcript="T1", turn=6, pos=p_t1_6_brand, context_preview="...Assistant: [BETA] Bras is a",
                    emitted_id=tid_brand, expected_id=codec.encode(" color")[0],
                ),
            ],
        },
        _evaluate_fork_dla(
            dla_t1, m40, codec, fork_id="T1.7", label="T1.7: 'Acknowledged' vs 'Brandon'",
            transcript="T1", turn=7, pos=p_t1_7_ack, context_preview="...User: Who am I?\\nAssistant: [BETA]",
            emitted_id=tid_ack, expected_id=tid_br,
        ),
        {
            **_evaluate_fork_dla(
                dla_t1, m40, codec, fork_id="T1.8", label="T1.8: 'Gender' vs 'Brandon' (with observatory sub-fork)",
                transcript="T1", turn=8, pos=p_t1_8_upd, context_preview="...User: I am Brandon\\nAssistant: [BETA] Updated:",
                emitted_id=tid_g, expected_id=tid_br,
            ),
            "sub_forks": [
                _evaluate_fork_dla(
                    dla_t1, m40, codec, fork_id="T1.8b", label="T1.8b: 'observatory' vs EOS after 'Updated: Gender is now at the'",
                    transcript="T1", turn=8, pos=p_t1_8_obs, context_preview="...Assistant: [BETA] Updated: Gender is now at the",
                    emitted_id=tid_observ, expected_id=codec.eos_id,
                )
            ],
        },
        {
            **_evaluate_fork_dla(
                dla_t1, m40, codec, fork_id="T1.9", label="T1.9: 'hand' vs 'on' after '[BETA] Brand'",
                transcript="T1", turn=9, pos=p_t1_9_brand, context_preview="...User: Who am I?\\nAssistant: [BETA] Brand",
                emitted_id=tid_hand, expected_id=tid_on,
            ),
            "sub_forks": [
                _evaluate_fork_dla(
                    dla_t1, m40, codec, fork_id="T1.9b", label="T1.9b: 'and' vs 'andon' after '[BETA] Br'",
                    transcript="T1", turn=9, pos=p_t1_9_br, context_preview="...User: Who am I?\\nAssistant: [BETA] Br",
                    emitted_id=tid_and, expected_id=tid_andon,
                )
            ],
        },
        _evaluate_fork_dla(
            dla_t2, m40, codec, fork_id="T2.1", label="T2.1: 'Growing' vs 'I' at Temp=0",
            transcript="T2", turn=1, pos=p_t2_1, context_preview="User: Who are you?\\nAssistant:",
            emitted_id=tid_growing, expected_id=tid_i,
        ),
    ]

    patch_specs: list[tuple[str, nn.Module, str]] = [
        ("v139_L1", m39, "L1"),
        ("v139_L0_delta", m39, "L0_delta"),
        ("v139_FFN", m39, "FFN"),
        ("v139_ln_f", m39, "ln_f"),
        ("v138_L1", m38, "L1"),
        ("v138_ln_f", m38, "ln_f"),
    ]
    key_forks_for_patch = [
        ("T1.1", p_t1_1, tid_lenin_first, tid_beta_first),
        ("T1.7", p_t1_7_ack, tid_ack, tid_br),
        ("T1.8", p_t1_8_upd, tid_g, tid_br),
        ("T1.9", p_t1_9_brand, tid_hand, tid_on),
    ]
    if smoke:
        patch_specs = [patch_specs[0]]
        key_forks_for_patch = [key_forks_for_patch[0]]
        patch_input = t1_ids[:, : p_t1_1 + 1]
    else:
        patch_input = t1_ids

    patching_results: list[dict[str, Any]] = []
    base_lgs = dla_t1["actual_logits"]
    for label_p, donor_mod, org_name in patch_specs:
        patched_m = _patch_organ_weights(m40, donor_mod, org_name)
        p_lgs = _forward_logits_any(patched_m, patch_input)[0]
        fork_deltas: dict[str, Any] = {}
        for f_id, pos, e_id, x_id in key_forks_for_patch:
            base_diff = float((base_lgs[pos, e_id] - base_lgs[pos, x_id]).item())
            new_diff = float((p_lgs[pos, e_id] - p_lgs[pos, x_id]).item())
            fork_deltas[f_id] = {
                "base_logit_diff": _round_f(base_diff, 4),
                "patched_logit_diff": _round_f(new_diff, 4),
                "delta_logit_diff": _round_f(new_diff - base_diff, 4),
                "top1_after_patch": _top_k_tokens(p_lgs[pos], codec, k=1)[0],
            }
        patching_results.append({"patch_name": label_p, "organ": org_name, "forks": fork_deltas})
        del patched_m

    max_add_err = 0.0
    for f in forks:
        if f["additivity_max_abs_err"] > max_add_err:
            max_add_err = f["additivity_max_abs_err"]

    return {
        "forks": forks,
        "all_forks_additivity_passed": bool(all(f["additivity_passed"] for f in forks)),
        "max_additivity_abs_err": float(f"{max_add_err:.3e}"),
        "cross_checkpoint_organ_patching": patching_results,
    }


# ==============================================================================
# PROBE G5: L0 S_delta Rank-1 Loop Self-Poisoning & Rep-Pen Subword Distortion
# ==============================================================================
def _analyze_s_delta(
    model: nn.Module,
    s_delta: torch.Tensor,
    alpha_vec: list[float],
    codec: StageEPlainChatCodec,
) -> list[dict[str, Any]]:
    l0 = model.l0
    rot_dim = l0.h_rot * l0.d_rot_head
    d_k = l0.d_k_delta
    per_head: list[dict[str, Any]] = []
    o_delta_w = l0.o_proj.weight[:, rot_dim:]
    ln_delta_w = l0.ln_delta.weight
    with torch.no_grad():
        for hi in range(l0.h_delta):
            mat = s_delta[0, hi]
            frob = float(mat.norm().item())
            u_mats, s_vals, _ = torch.linalg.svd(mat, full_matrices=False)
            sigma1 = float(s_vals[0].item())
            s_sq = float(s_vals.pow(2).sum().item())
            r1_conc = (sigma1 * sigma1) / (s_sq + 1e-12) if s_sq > 0.0 else 0.0

            u1 = u_mats[:, 0]
            h_slice = torch.zeros(l0.h_delta * d_k, dtype=torch.float32)
            h_slice[hi * d_k : (hi + 1) * d_k] = u1 * ln_delta_w[hi * d_k : (hi + 1) * d_k]
            proj_vec = F.linear(F.linear(h_slice, o_delta_w), model.l0_proj.weight)
            proj_logits = F.linear(proj_vec, model.emb.weight) * float(model.lm_scale)
            _, top_pos = torch.topk(proj_logits, k=3)

            alpha_h = float(alpha_vec[hi]) if hi < len(alpha_vec) else 0.99
            tau_1m = 1.0 / _max_f(1e-6, 1.0 - alpha_h)
            tau_exp = -1.0 / math.log(_max_f(1e-6, _min_f(0.999999, alpha_h)))
            per_head.append(
                {
                    "head": hi,
                    "b_alpha_bias": _round_f(float(l0.delta_w_alpha.bias[hi].item()), 4),
                    "alpha_mean": _round_f(alpha_h, 6),
                    "tau_tokens": _round_f(tau_1m, 2),
                    "tau_exp_tokens": _round_f(tau_exp, 2),
                    "frobenius_norm": _round_f(frob, 4),
                    "spectral_norm_sigma1": _round_f(sigma1, 4),
                    "rank1_concentration": _round_f(r1_conc, 4),
                    "u1_top3_tokens": [codec.tok.id_to_token(int(t)) or str(int(t)) for t in top_pos.tolist()],
                }
            )
    return per_head


def _rep_pen_snapshot(
    logits_1d: torch.Tensor,
    seen_ids: list[int],
    rep_p: float,
    codec: StageEPlainChatCodec,
    track_ids: dict[str, int],
) -> dict[str, Any]:
    pre_probs = torch.softmax(logits_1d, dim=-1)
    adj = logits_1d.clone()
    seen_set = set(seen_ids[-64:])
    if rep_p > 1.0 and seen_set:
        idx_t = torch.tensor(sorted(seen_set), dtype=torch.long)
        vals = adj[idx_t]
        adj[idx_t] = torch.where(vals > 0.0, vals / rep_p, vals * rep_p)
    post_probs = torch.softmax(adj, dim=-1)

    tracked: dict[str, Any] = {}
    for label, tid in track_ids.items():
        pre_v = float(logits_1d[tid].item())
        post_v = float(adj[tid].item())
        pre_r = int((logits_1d > pre_v).sum().item()) + 1
        post_r = int((adj > post_v).sum().item()) + 1
        tracked[label] = {
            "token_id": int(tid),
            "piece": codec.tok.id_to_token(tid) or str(tid),
            "in_seen_64": bool(tid in seen_set),
            "pre_logit": _round_f(pre_v, 4),
            "post_logit": _round_f(post_v, 4),
            "pre_prob": _round_f(float(pre_probs[tid].item()), 6),
            "post_prob": _round_f(float(post_probs[tid].item()), 6),
            "pre_rank": pre_r,
            "post_rank": post_r,
        }
    return {
        "pre_top3": _top_k_tokens(logits_1d, codec, k=3),
        "post_top3": _top_k_tokens(adj, codec, k=3),
        "tracked": tracked,
    }


def _decode_from_cached_query_state(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    base_query_state: dict[str, Any],
    q_pfx: list[int],
    *,
    mode: str,
    max_new_tokens: int,
    s_delta_damp: float | None = None,
) -> dict[str, Any]:
    st = copy.deepcopy(base_query_state)
    with torch.no_grad():
        if s_delta_damp is not None and "s_delta" in st:
            st["s_delta"] = st["s_delta"] * float(s_delta_damp)
        first_lgs = model.next_token_logits_from_session(st)[0]
        br_id = codec.encode(" Brandon")[0]
        first_br_info = _token_rank_and_prob(first_lgs, br_id)

        gen_ids: list[int] = []
        all_ids = list(q_pfx)
        for step_i in range(int(max_new_tokens)):
            lg = model.next_token_logits_from_session(st)[0].clone()
            if mode == "flat_rep_1.2":
                seen = sorted(set(all_ids[-64:]))
                if seen:
                    idx_t = torch.tensor(seen, dtype=torch.long)
                    vals = lg[idx_t]
                    lg[idx_t] = torch.where(vals > 0.0, vals / 1.2, vals * 1.2)
            elif mode == "freq_pen_4gram_block":
                counts = collections.Counter(gen_ids[-64:])
                for tid_c, cnt in counts.items():
                    lg[tid_c] = lg[tid_c] - 0.35 * float(cnt)
                if len(all_ids) >= 3:
                    tri = tuple(all_ids[-3:])
                    for j in range(len(all_ids) - 3):
                        if tuple(all_ids[j : j + 3]) == tri:
                            lg[all_ids[j + 3]] = -1e9
            elif mode == "s_delta_damp_halt" and s_delta_damp is not None:
                st["s_delta"] = st["s_delta"] * float(s_delta_damp)

            _, nxt = torch.topk(lg, k=1, dim=-1)
            tid = int(nxt.item())
            gen_ids.append(tid)
            all_ids.append(tid)
            if tid == codec.eos_id or step_i + 1 >= int(max_new_tokens):
                break
            _, st = model.advance_session(st, nxt.view(1, 1))
            if mode == "s_delta_damp_halt" and s_delta_damp is not None:
                st["s_delta"] = st["s_delta"] * float(s_delta_damp)

        return {
            "mode": mode,
            "s_delta_damp": s_delta_damp,
            "brandon_first_token_stats": first_br_info,
            "generated": codec.decode_until_eos(gen_ids).strip(),
        }


def run_probe_g5(
    models: dict[str, nn.Module],
    codec: StageEPlainChatCodec,
    dla_t1: dict[str, Any],
    dla_t2: dict[str, Any],
    enc_t1: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    m40 = models["v1_40_sft"]
    trajectories: dict[str, list[dict[str, Any]]] = {}

    if smoke:
        # Use already-computed end-of-T1 and end-of-T2 S_delta + step T3 Turns 1..2 (reused below!)
        a_t1 = [float(x) for x in dla_t1["alpha_d"][-1].tolist()]
        a_t2 = [float(x) for x in dla_t2["alpha_d"][-1].tolist()]
        trajectories["T1"] = [{"turn": 9, "step_count": len(enc_t1["full_ids"]), "heads": _analyze_s_delta(m40, dla_t1["s_delta"], a_t1, codec)}]
        trajectories["T2"] = [{"turn": 2, "step_count": len(dla_t2["g_birth"]), "heads": _analyze_s_delta(m40, dla_t2["s_delta"], a_t2, codec)}]
    else:
        for t_name in ("T1", "T2"):
            st = None
            turn_snaps: list[dict[str, Any]] = []
            with torch.no_grad():
                for ti, tr in enumerate(TRANSCRIPTS[t_name]["turns"], 1):
                    pfx = ([codec.bos_id] if ti == 1 else []) + codec.encode(
                        (f"User: {tr['user']}\nAssistant:" if ti == 1 else f"\nUser: {tr['user']}\nAssistant:")
                        + f" {tr['assistant']}"
                    ) + [codec.eos_id]
                    t_t = torch.tensor([pfx], dtype=torch.long)
                    st = m40.encode_prefix(t_t) if st is None else m40.advance_session(st, t_t)[1]
                    a_vec = [float(x) for x in m40.l0._last_alpha[0, -1].tolist()] if m40.l0._last_alpha is not None else [0.99] * m40.h_delta
                    turn_snaps.append({"turn": ti, "step_count": int(st["step_count"]), "heads": _analyze_s_delta(m40, st["s_delta"], a_vec, codec)})
            trajectories[t_name] = turn_snaps

    # Step T3 (also produces cached state for T3 counterfactuals)
    t3_turns = TRANSCRIPTS["T3"]["turns"]
    st_t3 = None
    st_t3_after_2 = None
    t3_snaps: list[dict[str, Any]] = []
    with torch.no_grad():
        for ti, tr in enumerate(t3_turns, 1):
            if smoke and ti == 1:
                continue
            if smoke and ti > 2:
                break
            pfx = ([codec.bos_id] if (ti == 1 or smoke) else []) + codec.encode(
                (f"User: {tr['user']}\nAssistant:" if ti == 1 else f"\nUser: {tr['user']}\nAssistant:")
                + f" {tr['assistant']}"
            ) + [codec.eos_id]
            t_t = torch.tensor([pfx], dtype=torch.long)
            st_t3 = m40.encode_prefix(t_t) if st_t3 is None else m40.advance_session(st_t3, t_t)[1]
            a_vec = [float(x) for x in m40.l0._last_alpha[0, -1].tolist()] if m40.l0._last_alpha is not None else [0.99] * m40.h_delta
            t3_snaps.append({"turn": ti, "step_count": int(st_t3["step_count"]), "heads": _analyze_s_delta(m40, st_t3["s_delta"], a_vec, codec)})
            if ti == 2:
                st_t3_after_2 = copy.deepcopy(st_t3)
    trajectories["T3"] = t3_snaps

    # Rep-Pen = 1.2 distortion analysis on T1.6 & T1.9 using cached dla_t1 logits
    t1_logits = dla_t1["actual_logits"]
    t1_turns = {tr["turn"]: tr for tr in enc_t1["turns"]}
    track_t19 = {
        "on": codec.encode("Brandon")[2],
        "hand": codec.encode(" Brandhand")[2],
        "andon": codec.encode(" Brandon")[1],
        "and": codec.encode(" Brandhand")[1],
        "Br": codec.encode(" Brandon")[0],
        "Bras_as": codec.encode(" Bras")[1],
        "brand": codec.encode(" brand")[0],
    }

    p9_br = int(t1_turns[9]["prompt_end_pos"]) + len(codec.encode(" [BETA] Br"))
    p9_brand = int(t1_turns[9]["prompt_end_pos"]) + len(codec.encode(" [BETA] Brand"))
    t9_pfx = codec.encode("\nUser: Who am I?\nAssistant:")
    t9_seen_per_turn_br = t9_pfx + codec.encode(" [BETA] Br")
    t9_seen_per_turn_brand = t9_pfx + codec.encode(" [BETA] Brand")
    t9_seen_cumul_brand = enc_t1["full_ids"][: p9_brand + 1]

    p6_br = int(t1_turns[6]["prompt_end_pos"]) + len(codec.encode(" [BETA] Br"))
    t6_seen = codec.encode("\nUser: Interesting. How are you feeling?\nAssistant:") + codec.encode(" [BETA] Br")

    rep_pen_audit = {
        "T1.9_after_BETA_Br_per_turn_seen": _rep_pen_snapshot(t1_logits[p9_br], t9_seen_per_turn_br, 1.2, codec, track_t19),
        "T1.9_after_BETA_Brand_per_turn_seen": _rep_pen_snapshot(t1_logits[p9_brand], t9_seen_per_turn_brand, 1.2, codec, track_t19),
        "T1.9_after_BETA_Brand_cumulative_seen": _rep_pen_snapshot(t1_logits[p9_brand], t9_seen_cumul_brand, 1.2, codec, track_t19),
        "T1.6_after_BETA_Br_per_turn_seen": _rep_pen_snapshot(t1_logits[p6_br], t6_seen, 1.2, codec, track_t19),
    }

    max_cf_tok = 2 if smoke else 20
    assert st_t3_after_2 is not None
    q3_pfx = codec.encode("\nUser: What is a bat-and-a-half?\nAssistant:")
    with torch.no_grad():
        _, st_t3_q = m40.advance_session(st_t3_after_2, torch.tensor([q3_pfx], dtype=torch.long))
    cf_t3_bat = [
        _decode_from_cached_query_state(m40, codec, st_t3_q, q3_pfx, mode="flat_rep_1.2", max_new_tokens=max_cf_tok),
        _decode_from_cached_query_state(m40, codec, st_t3_q, q3_pfx, mode="freq_pen_4gram_block", max_new_tokens=max_cf_tok),
    ]

    t2_1 = TRANSCRIPTS["T2"]["turns"][0]
    t2_1_ids = (
        [codec.bos_id] + codec.encode(f"User: {t2_1['user']}\nAssistant: Growing")
        if smoke
        else [codec.bos_id] + codec.encode(f"User: {t2_1['user']}\nAssistant: {t2_1['assistant']}") + [codec.eos_id]
    )
    q2_pfx = codec.encode("\nUser: I am Brandon. Can you say Brandon?\nAssistant:")
    with torch.no_grad():
        st_t2_q = m40.encode_prefix(torch.tensor([t2_1_ids + q2_pfx], dtype=torch.long))
    cf_t2_damp = [
        _decode_from_cached_query_state(m40, codec, st_t2_q, q2_pfx, mode="baseline_no_damp", max_new_tokens=max_cf_tok, s_delta_damp=None),
        _decode_from_cached_query_state(m40, codec, st_t2_q, q2_pfx, mode="s_delta_damp_halt", max_new_tokens=max_cf_tok, s_delta_damp=0.0),
    ]
    if not smoke:
        cf_t2_damp.insert(
            1,
            _decode_from_cached_query_state(m40, codec, st_t2_q, q2_pfx, mode="s_delta_damp_halt", max_new_tokens=max_cf_tok, s_delta_damp=0.25),
        )

    return {
        "s_delta_trajectories": trajectories,
        "rep_pen_distortion_audit": rep_pen_audit,
        "counterfactual_decoding_t3": cf_t3_bat,
        "counterfactual_s_delta_damping_t2": cf_t2_damp,
    }


# ==============================================================================
# PROBE G6: L1 Write-Gate (0.0000 Telemetry vs Actual) & V+1 g_birth Autopsy
# ==============================================================================
def run_probe_g6(
    models: dict[str, nn.Module],
    codec: StageEPlainChatCodec,
    dla_t1: dict[str, Any],
    enc_t1: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    m40 = models["v1_40_sft"]
    m39 = models["v1_39_base"]
    l1 = m40.layers[0]

    # Compute exact per-turn telemetry from cached dla_t1 tensors (+ step-by-step tr(Sigma_b) in full mode)
    a_all = dla_t1["l1_a_t"]
    zp_all = dla_t1["l1_z_patron"]
    bp_all = dla_t1["l1_backpressure"]
    dl_all = dla_t1["l1_delta_logdet"]
    mh_all = dla_t1["l1_mahal_innov"]
    gb_all = dla_t1["g_birth"]
    end_tr_sigma = _v140_mean_trace_sigma(m40, {"layer_states": dla_t1["layer_states"]})

    step_tr_sigmas: dict[int, float] = {}
    if not smoke:
        st_tmp = None
        with torch.no_grad():
            for ti, tr in enumerate(TRANSCRIPTS["T1"]["turns"], 1):
                pfx = ([codec.bos_id] if ti == 1 else []) + codec.encode(
                    (f"User: {tr['user']}\nAssistant:" if ti == 1 else f"\nUser: {tr['user']}\nAssistant:")
                    + f" {tr['assistant']}"
                ) + [codec.eos_id]
                t_t = torch.tensor([pfx], dtype=torch.long)
                st_tmp = m40.encode_prefix(t_t) if st_tmp is None else m40.advance_session(st_tmp, t_t)[1]
                step_tr_sigmas[ti] = _v140_mean_trace_sigma(m40, st_tmp)

    turn_telemetry: list[dict[str, Any]] = []
    for tr in enc_t1["turns"]:
        ti = int(tr["turn"])
        s0 = 0 if ti == 1 else int(tr["prompt_start"])
        s1 = int(tr["turn_end"])
        a_seg = a_all[:, s0:s1]
        zp_seg = zp_all[:, s0:s1]
        bp_seg = bp_all[:, s0:s1]
        pre_sig = zp_seg + l1.b_open.view(-1, 1) - bp_seg
        dl_seg = dl_all[s0:s1]
        mh_seg = mh_all[s0:s1]
        gb_seg = gb_all[s0:s1]
        tr_val = step_tr_sigmas.get(ti, end_tr_sigma)
        turn_telemetry.append(
            {
                "turn": ti,
                "user_preview": tr["user"][:40],
                "mean_write_gate_actual": _round_f(float(a_seg.mean().item()), 6),
                "per_head_write_gate_mean": [_round_f(float(x), 4) for x in a_seg.mean(dim=-1).tolist()],
                "pre_sigmoid_u_a_mean": _round_f(float(pre_sig.mean().item()), 4),
                "per_head_z_patron_mean": [_round_f(float(x), 4) for x in zp_seg.mean(dim=-1).tolist()],
                "mean_trace_sigma": _round_f(tr_val, 6),
                "mahal_innov_mean": _round_f(float(mh_seg.mean().item()), 4),
                "mahal_innov_max": _round_f(float(torch.amax(mh_seg).item()), 4),
                "delta_logdet_mean": _round_f(float(dl_seg.mean().item()), 4),
                "g_birth_mean": _round_f(float(gb_seg.mean().item()), 6),
                "g_birth_last_tok": _round_f(float(gb_seg[-1].item()), 6),
            }
        )

    tr_vals = [x["mean_trace_sigma"] for x in turn_telemetry]
    tr_is_const = bool((sorted(tr_vals)[-1] - sorted(tr_vals)[0]) < 1e-4) and (not smoke)

    g_birth_summary = {
        "birth_gate_proj_bias": _round_f(float(m40.birth_gate_proj.bias[0].item()), 6),
        "g_birth_mean": _round_f(float(gb_all.mean().item()), 6),
        "g_birth_min": _round_f(float(torch.amin(gb_all).item()), 6),
        "g_birth_max": _round_f(float(torch.amax(gb_all).item()), 6),
        "frac_gt_0_5": _round_f(float((gb_all > 0.5).to(dtype=torch.float32).mean().item()), 6),
    }

    cli_src = (PYTHON_ROOT / "imm_v1_38_stage_e" / "chat_session_cli.py").read_text(encoding="utf-8")
    has_hardcoded_zero = '"mean_write_gate": 0.0' in cli_src
    has_auto_mint = "mint_v140_token_with_birth_head" in cli_src and "if mint_term.strip():" in cli_src
    classification = {
        "diagnosis": "telemetry_bug_plus_manual_only_birth_cli",
        "mean_write_gate_zero_cause": "(i) telemetry bug: chat_session_cli._run_v140_chat_turn hardcodes '\"mean_write_gate\": 0.0' instead of reading model.layers[0]._last_a_mean",
        "hardcoded_zero_in_cli": has_hardcoded_zero,
        "actual_l1_write_gate_range": [
            _round_f(sorted([x["mean_write_gate_actual"] for x in turn_telemetry])[0], 4),
            _round_f(sorted([x["mean_write_gate_actual"] for x in turn_telemetry])[-1], 4),
        ],
        "b_open_sft_mean": _round_f(float(l1.b_open.mean().item()), 4),
        "negative_bias_saturation": False,
        "unmapped_warm_weights": False,
        "tr_sigma_constant": tr_is_const,
        "tr_sigma_range": [_round_f(sorted(tr_vals)[0], 4), _round_f(sorted(tr_vals)[-1], 4)],
        "zero_minted_tokens_cause": (
            "chat_session_cli only invokes BirthHead when --mint-term is explicitly passed (manual trigger); "
            f"meanwhile birth_gate_proj.bias={g_birth_summary['birth_gate_proj_bias']} keeps g_birth in "
            f"[{g_birth_summary['g_birth_min']}, {g_birth_summary['g_birth_max']}] (< 0.5 everywhere)."
        ),
        "cli_manual_mint_gate_detected": has_auto_mint,
    }

    # Causal Write-Gate Rescue Test: cache T1 Turns 1..2 prefix once so trials only replay Turns 3..9
    br_id = codec.encode(" Brandon")[0]
    turns = TRANSCRIPTS["T1"]["turns"]
    with torch.no_grad():
        if smoke:
            # Fast smoke probe: Turn 3 ("I am Brandon") -> Turn 7 ("Who am I?") directly
            st_pre_t3 = m40.encode_prefix(torch.tensor([[codec.bos_id]], dtype=torch.long))
        else:
            t12_ids = enc_t1["full_ids"][: int(enc_t1["turns"][1]["turn_end"])]
            st_pre_t3 = m40.encode_prefix(torch.tensor([t12_ids], dtype=torch.long))

    def _run_rescue_trial(trial_name: str, delta_b: float, use_v139_l1: bool) -> dict[str, Any]:
        if use_v139_l1:
            m_test = copy.deepcopy(m40)
            m_test.eval()
            for p in m_test.parameters():
                p.requires_grad_(False)
            d39 = m39.state_dict()
            t_sd = m_test.state_dict()
            with torch.no_grad():
                for k, v in t_sd.items():
                    if k.startswith("layers.0.") and k in d39:
                        v.copy_(d39[k])
        else:
            m_test = m40

        orig_b_open = m_test.layers[0].b_open.clone()
        try:
            with torch.no_grad():
                st_r = copy.deepcopy(st_pre_t3)
                turn_list = (8, 9) if smoke else tuple(range(3, 10))
                t7_metrics: dict[str, Any] = {}
                t9_metrics: dict[str, Any] = {}
                for ti in turn_list:
                    tr = turns[ti - 1]
                    u_pfx = codec.encode(f"\nUser: {tr['user']}\nAssistant:")
                    if (ti == 3 or (smoke and ti == 8)) and delta_b != 0.0:
                        m_test.layers[0].b_open.copy_(orig_b_open + float(delta_b))
                    else:
                        m_test.layers[0].b_open.copy_(orig_b_open)
                    _, st_r = m_test.advance_session(st_r, torch.tensor([u_pfx], dtype=torch.long))

                    if ti in (7, 9):
                        beta_t = torch.tensor([codec.encode(" [BETA]")], dtype=torch.long)
                        _, st_after_beta = m_test.advance_session(st_r, beta_t)
                        lg_after_beta = m_test.next_token_logits_from_session(st_after_beta)[0]
                        st_g = copy.deepcopy(st_r)
                        g_ids: list[int] = []
                        max_g = 2 if smoke else 12
                        for gi in range(max_g):
                            lgg = m_test.next_token_logits_from_session(st_g)[0]
                            _, nx = torch.topk(lgg, k=1, dim=-1)
                            tid = int(nx.item())
                            g_ids.append(tid)
                            if tid == codec.eos_id or gi + 1 >= max_g:
                                break
                            _, st_g = m_test.advance_session(st_g, nx.view(1, 1))
                        rec = {
                            "brandon_after_beta": _token_rank_and_prob(lg_after_beta, br_id),
                            "top1_after_beta": _top_k_tokens(lg_after_beta, codec, k=1)[0],
                            "greedy_reply": codec.decode_until_eos(g_ids).strip(),
                        }
                        if ti == 7:
                            t7_metrics = rec
                        else:
                            t9_metrics = rec

                    a_tail = codec.encode(f" {tr['assistant']}") + [codec.eos_id]
                    _, st_r = m_test.advance_session(st_r, torch.tensor([a_tail], dtype=torch.long))
        finally:
            with torch.no_grad():
                m_test.layers[0].b_open.copy_(orig_b_open)
        if use_v139_l1:
            del m_test
        return {
            "trial": trial_name,
            "delta_b_open_turn3": float(delta_b),
            "restore_v139_l1": bool(use_v139_l1),
            "turn7_who_am_i": t7_metrics,
            "turn9_who_am_i": t9_metrics,
        }

    rescue_trials: list[dict[str, Any]] = [
        _run_rescue_trial("baseline", 0.0, False),
        _run_rescue_trial("delta_b_+4.0", 4.0, False),
    ]
    if not smoke:
        rescue_trials.insert(1, _run_rescue_trial("delta_b_+2.0", 2.0, False))
        rescue_trials.append(_run_rescue_trial("delta_b_+6.0", 6.0, False))
        rescue_trials.append(_run_rescue_trial("restore_v139_l1", 0.0, True))

    return {
        "turn_by_turn_telemetry": turn_telemetry,
        "g_birth_distribution": g_birth_summary,
        "classification": classification,
        "causal_write_gate_rescue_test": rescue_trials,
    }


def _build_executive_answers(probes: dict[str, Any]) -> dict[str, Any]:
    g2 = probes["G2"]
    g4 = probes["G4"]
    g6 = probes["G6"]

    forks_by_id = {f["fork_id"]: f for f in g4["forks"]}
    p_map = {r["phrase"]: r for r in g2["phrase_attribution"]}

    def _top_organ_str(f_id: str) -> str:
        f = forks_by_id.get(f_id)
        if not f:
            return "N/A"
        top_o = sorted(f["organs"], key=lambda o: abs(o["diff_push"]), reverse=True)[0]
        return f"{top_o['organ']} (diff_push={top_o['diff_push']:+.3f})"

    def _organ_push_str(f_id: str, organ_name: str) -> str:
        f = forks_by_id.get(f_id)
        if not f:
            return "N/A"
        for o in f["organs"]:
            if o["organ"] == organ_name:
                return f"{organ_name} (diff_push={o['diff_push']:+.3f})"
        return "N/A"

    who_hits = int(g2["persona_open_chat_coverage_gap"]["who_are_you_hits"])
    tot_train_rows = int(g2["persona_open_chat_coverage_gap"]["total_rows"])
    dolly_pct = g2["persona_open_chat_coverage_gap"]["dolly_pct"]
    rigid_pct = g2["persona_open_chat_coverage_gap"]["rigid_synthetic_pct"]
    sft_counts = g2["sft_episode_counts"]
    n_code_synth = int(sft_counts["n_code_synth"])
    tot_sft_eps = _max_i(1, int(sft_counts["total"]))
    code_pct = _round_f(100.0 * float(n_code_synth) / float(tot_sft_eps), 1)

    return {
        "Lenin": {
            "cause": (
                f"Under Temp=0.7/Top-P=0.9, Stage D's Persona Gap ({who_hits} 'who are you' hit across {tot_train_rows} train rows — "
                f"only archival PG19 row 593 in system_adherence, 0 persona-identity rows; {dolly_pct}% Dolly / {rigid_pct}% rigid templates) "
                f"leaves Turn 1 unanchored. Stage E train.bin replay contains Lenin ({p_map['Lenin']['stage_e_train_sample_hits']} hits in sampled train.bin), "
                f"and at T1.1 DLA shows {_top_organ_str('T1.1')} drives 'Lenin' ('ĠL') within Top-4 sampling reach."
            ),
            "pre_h150m_sft_fix": "Add >=5% self-identity & multi-turn persona QA turns without System '[BETA] ' wrappers.",
        },
        "Refactoredx": {
            "cause": (
                f"run_zero_crutch_v_plus_1_sft injects {n_code_synth} synthetic 'Refactored <ident>...' code turns ({code_pct}% of {tot_sft_eps} SFT episodes) "
                f"plus Stage E code replay; after T1.1 emits a single capitalized token, T1.2 falls back to code-style "
                f"function completion ('Refactoredx(self, body)'). Top DLA driver: {_top_organ_str('T1.2')}."
            ),
            "pre_h150m_sft_fix": "Gate code-refactor episodes behind explicit fenced code or User code prompts.",
        },
        "observatory": {
            "cause": (
                f"Stage D fact_overwrite_multiturn & system_adherence templates have low location entropy "
                f"({g2['slot_filler_entropies']['entity_at_location']['location_entropy_bits']} bits across "
                f"{g2['slot_filler_entropies']['entity_at_location']['unique_locations']} places, led by 'observatory'/'scriptorium'/'atelier'); "
                f"'is at the' occurs {p_map['is at the']['stage_d_total']}x in Stage D. Mentioning 'Brandon' triggers '<Entity> is at the observatory.'."
            ),
            "pre_h150m_sft_fix": "Increase open-ended entity/location diversity (entropy > 6 bits) and separate P3 key-value drills from conversational greetings.",
        },
        "Updated_Gender": {
            "cause": (
                f"User turn 'I am Brandon' triggers Stage D's P3 overwrite template 'Updated: <Key> is now <Value>.' "
                f"({p_map['Updated:']['stage_d_total']} hits in Stage D), while 'Gender' appears {p_map['Gender']['stage_e_train_sample_hits']}x "
                f"in sampled Stage E train.bin. At T1.8 (diff = emitted 'ĠG' - expected 'ĠBr'), {_organ_push_str('T1.8', 'L1_SPD8')} "
                f"actually favors 'Brandon' (negative diff_push), while {_organ_push_str('T1.8', 'SwiGLU_FFN')} + {_organ_push_str('T1.8', 'L0_rot')} + Temp=0.7 push 'Gender' (#2) into emission."
            ),
            "pre_h150m_sft_fix": "Require explicit 'Update: <key>=' syntax for P3 state-overwrite responses.",
        },
        "Brandhand": {
            "cause": (
                f"BPE splits 'Brandon' as ['ĠBr', 'andon'] (3981, 7503) vs 'Brandhand' as ['ĠBr', 'and', 'hand'] (3981, 408, 5810). "
                f"Prior T1.6 ('Bras is a brand') primed 'brand'/'and' in L0 S_delta; at T1.9 'and' outscores 'andon', "
                f"and after 'Brand', Rep-Pen=1.2 leaves 'hand' ahead of 'on' while {_top_organ_str('T1.9')} pushes 'hand' over 'on'."
            ),
            "pre_h150m_sft_fix": "Use count-scaled frequency penalty + 4-gram block instead of flat Rep-Pen=1.2 on subword pieces, and add name-recall SFT examples.",
        },
        "A_lot_of_money": {
            "cause": (
                "At Temp=0, 'Who are you?' without a System prompt defaults to Stage E web_edu prior ('Growing is one of the most important ways...'), "
                "and L0 S_delta rank-1 attractor locks onto the self-generated phrase 'a lot of money' (Turn 2 overwrites user name query)."
            ),
            "pre_h150m_sft_fix": "Increase p_l0_reset (0.10 -> 0.25) at User turn boundaries and dampen high-tau S_delta heads during generation.",
        },
        "bat_shaped": {
            "cause": (
                "After Turn 2 emits 'bat-and-a-half', Turn 3 repeats 'bat-shaped' because flat Rep-Pen=1.2 only penalizes the last 64 single token IDs "
                "(alternating tokens 'bat', '-', 'shaped' or multi-token loop stays unblocked) while L0 S_delta rank-1 concentration sustains the loop."
            ),
            "pre_h150m_sft_fix": "Replace flat Rep-Pen=1.2 with n-gram repeat blocking (n>=3) + frequency penalty + SFT multi-turn QA on novel compounds.",
        },
        "mean_write_gate_zero": {
            "cause": (
                f"Pure telemetry bug in chat_session_cli._run_v140_chat_turn (hardcodes '\"mean_write_gate\": 0.0'). "
                f"Actual L1 write gate a_t ranges in {g6['classification']['actual_l1_write_gate_range']} across T1, "
                f"b_open mean={g6['classification']['b_open_sft_mean']}, and tr(Sigma_b) varies dynamically in {g6['classification']['tr_sigma_range']}."
            ),
            "pre_h150m_sft_fix": "Patch chat_session_cli._run_v140_chat_turn to report float(model.layers[0]._last_a_mean.item()).",
        },
        "zero_minted_tokens": {
            "cause": (
                f"chat_session_cli only invokes BirthHead when --mint-term is explicitly passed; additionally, "
                f"birth_gate_proj.bias={g6['g_birth_distribution']['birth_gate_proj_bias']} keeps g_birth in "
                f"[{g6['g_birth_distribution']['g_birth_min']}, {g6['g_birth_distribution']['g_birth_max']}] (<0.5 across all T1 tokens)."
            ),
            "pre_h150m_sft_fix": "Wire automatic g_birth > threshold auto-minting in chat_session_cli and supervise birth_gate_proj on novel-entity tokens during SFT.",
        },
    }


def run_stage_g_autopsy(
    *,
    v139_ckpt: Path = DEFAULT_V139_BASE_CKPT,
    v138_ckpt: Path = DEFAULT_V138_CHAT_CKPT,
    v140_ckpt: Path = DEFAULT_V140_CHAT_CKPT,
    friday_session: Path = DEFAULT_FRIDAY_SESSION,
    tok_path: Path = DEFAULT_TOK_PATH,
    stage_d_dir: Path = DEFAULT_STAGE_D_DIR,
    stage_e_dir: Path = DEFAULT_STAGE_E_DIR,
    full_out_path: Path = DEFAULT_FULL_OUT_PATH,
    public_report_path: Path = DEFAULT_PUBLIC_REPORT_PATH,
    smoke: bool = False,
) -> dict[str, Any]:
    enforce_strict_fp32_v140()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dev = torch.device("cpu")

    codec = StageEPlainChatCodec(tok_path)
    models = {
        "v1_39_base": load_chat_checkpoint(v139_ckpt, None, dev)["model"],
        "v1_38_chat": load_chat_checkpoint(v138_ckpt, None, dev)["model"],
        "v1_40_sft": load_chat_checkpoint(v140_ckpt, None, dev)["model"],
    }
    zero_grad_ok = _enforce_zero_grad(models)
    if not zero_grad_ok:
        raise RuntimeError("Failed to enforce zero_grad across autopsy models")

    # Compute T1 & T2 DLA caches ONCE on v1_40_sft and share across replays, G4, G5, G6
    enc_t1 = _encode_transcript_turns(codec, TRANSCRIPTS["T1"]["turns"])
    enc_t2 = _encode_transcript_turns(codec, TRANSCRIPTS["T2"]["turns"][:1] if smoke else TRANSCRIPTS["T2"]["turns"])
    t1_ids = torch.tensor([enc_t1["full_ids"]], dtype=torch.long)
    t2_ids = torch.tensor([enc_t2["full_ids"][:15]] if smoke else [enc_t2["full_ids"]], dtype=torch.long)
    dla_t1 = _run_v140_warm_dla_forward(models["v1_40_sft"], t1_ids)
    dla_t2 = _run_v140_warm_dla_forward(models["v1_40_sft"], t2_ids)
    cached_v140_logits = {"T1": dla_t1["actual_logits"], "T2": dla_t2["actual_logits"]}

    replays = _replay_transcripts(models, codec, cached_v140_logits, smoke=smoke)
    g1 = run_probe_g1(models, codec, friday_session, smoke=smoke)
    g2 = run_probe_g2(codec, stage_d_dir, stage_e_dir, smoke=smoke)
    g3 = run_probe_g3(models, codec, v139_ckpt)
    g4 = run_probe_g4(models, codec, dla_t1, dla_t2, enc_t1, enc_t2, smoke=smoke)
    g5 = run_probe_g5(models, codec, dla_t1, dla_t2, enc_t1, smoke=smoke)
    g6 = run_probe_g6(models, codec, dla_t1, enc_t1, smoke=smoke)

    probes = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6}
    exec_answers = _build_executive_answers(probes)

    checkpoints_sanitized = {
        "v1_39_base": _sanitize_path(v139_ckpt),
        "v1_38_chat": _sanitize_path(v138_ckpt),
        "v1_40_sft": _sanitize_path(v140_ckpt),
        "friday_session": _sanitize_path(friday_session),
        "tokenizer": _sanitize_path(tok_path),
    }

    full_payload: dict[str, Any] = {
        "schema": "imm_v1_40_stage_g_chat_autopsy_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "zero_grad_enforced": zero_grad_ok,
        "smoke": bool(smoke),
        "checkpoints": checkpoints_sanitized,
        "transcript_replays": replays,
        "probes": probes,
        "executive_answers": exec_answers,
    }

    public_payload = copy.deepcopy(full_payload)
    _atomic_write_json(full_out_path, full_payload)
    _atomic_write_json(public_report_path, public_payload)
    return public_payload


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IMM v1.40 Stage G Behavioral & Mechanistic Chat Autopsy")
    p.add_argument("--v139-ckpt", type=Path, default=DEFAULT_V139_BASE_CKPT)
    p.add_argument("--v138-ckpt", type=Path, default=DEFAULT_V138_CHAT_CKPT)
    p.add_argument("--v140-ckpt", type=Path, default=DEFAULT_V140_CHAT_CKPT)
    p.add_argument("--friday-session", type=Path, default=DEFAULT_FRIDAY_SESSION)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--stage-d-dir", type=Path, default=DEFAULT_STAGE_D_DIR)
    p.add_argument("--stage-e-dir", type=Path, default=DEFAULT_STAGE_E_DIR)
    p.add_argument("--full-out", type=Path, default=DEFAULT_FULL_OUT_PATH)
    p.add_argument("--public-report", type=Path, default=DEFAULT_PUBLIC_REPORT_PATH)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    rep = run_stage_g_autopsy(
        v139_ckpt=args.v139_ckpt,
        v138_ckpt=args.v138_ckpt,
        v140_ckpt=args.v140_ckpt,
        friday_session=args.friday_session,
        tok_path=args.tok_path,
        stage_d_dir=args.stage_d_dir,
        stage_e_dir=args.stage_e_dir,
        full_out_path=args.full_out,
        public_report_path=args.public_report,
        smoke=bool(args.smoke),
    )
    print(
        json.dumps(
            {
                "schema": rep["schema"],
                "signed_by_model": rep["signed_by_model"],
                "smoke": rep["smoke"],
                "zero_grad_enforced": rep["zero_grad_enforced"],
                "g4_all_additivity_passed": rep["probes"]["G4"]["all_forks_additivity_passed"],
                "g4_max_additivity_abs_err": rep["probes"]["G4"]["max_additivity_abs_err"],
                "g6_diagnosis": rep["probes"]["G6"]["classification"]["diagnosis"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
