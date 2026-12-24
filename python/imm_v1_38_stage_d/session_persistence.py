"""Bit-exact Session Persistence (D4), Incremental Cross-Session Rollout & muP 1/m_ff Optimizer Fix."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
from typing import Any, Iterator
import uuid

import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_19_ext.datasets_1_19 import EOS_ID, PAD_ID
from imm_v1_38_precursor.models_1_38 import (
    CausalTFRoPEFairLM,
    GatedDeltaNetFairLM,
    V138_TIERS,
    _Wave5ParallelIMMDualBaseLM,
    _fp64_linear,
    _fp64_tied_logits,
    build_v138_optimizer,
    enforce_strict_fp32,
    sample_next_token,
)
from imm_v1_38_stage_d import SIGNED_BY_MODEL

BASE_S250K_FF_ROT = float(V138_TIERS["S_250k"]["ff_rot_w6"])
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@contextmanager
def session_file_lock(sessions_dir: Path | str, session_id: str) -> Iterator[None]:
    """Acquire an exclusive cross-process advisory lock for a session_id via fcntl.flock."""
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(f"Unsafe session_id for lockfile: {session_id!r}")
    sdir = Path(sessions_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    lock_path = sdir / f".{session_id}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _clone_cpu_obj(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone().cpu().contiguous()
    if isinstance(obj, tuple):
        return tuple(_clone_cpu_obj(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_cpu_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_cpu_obj(v) for k, v in obj.items()}
    return obj


def _move_to_device(obj: Any, device: torch.device | str) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device).contiguous()
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def _unwrap_base_model(model: nn.Module) -> nn.Module:
    return getattr(model, "base_model", model)


def _is_dynamic_wrapper(model: nn.Module) -> bool:
    return (
        hasattr(model, "base_model")
        and hasattr(model, "export_ext_vocab")
        and hasattr(model, "next_token_logits_from_session")
    )


def _is_v139_model(model: nn.Module) -> bool:
    base = _unwrap_base_model(model)
    return type(base).__name__ == "IMMPureLM_v1_39"


def compute_bundle_o1_bytes(model: nn.Module, state_bundle: dict[str, Any]) -> int:
    """Return exact serialized recurrent O(1) tensor footprint in bytes (IMM / GDN; KV bytes for TF)."""
    base = _unwrap_base_model(model)
    if isinstance(base, _Wave5ParallelIMMDualBaseLM) or _is_v139_model(base):
        tensors: list[torch.Tensor] = [state_bundle["conv_ring"], state_bundle["s_rot"]]
        if "s_delta" in state_bundle and isinstance(state_bundle["s_delta"], torch.Tensor):
            tensors.append(state_bundle["s_delta"])
        for l_state in state_bundle["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return int(sum(int(t.numel()) * int(t.element_size()) for t in tensors))
    if isinstance(base, GatedDeltaNetFairLM):
        return int(sum(int(t.numel()) * int(t.element_size()) for t in state_bundle["states"]))
    if isinstance(base, CausalTFRoPEFairLM):
        total = 0
        for kv in state_bundle["kv_caches"]:
            for t in kv:
                total += int(t.numel()) * int(t.element_size())
        return int(total)
    raise TypeError(f"Unsupported arm type: {type(model).__name__}")


def _arm_kind(model: nn.Module) -> str:
    base = _unwrap_base_model(model)
    if _is_v139_model(base):
        return "IMM-PureLM-v1.39"
    if isinstance(base, _Wave5ParallelIMMDualBaseLM):
        return "IMM-PureLM"
    if isinstance(base, GatedDeltaNetFairLM):
        return "GatedDeltaNet-Fair-LM"
    if isinstance(base, CausalTFRoPEFairLM):
        return "CausalTF-RoPE-Fair-LM"
    raise TypeError(f"Unsupported model class for session persistence: {type(model).__name__}")


@torch.no_grad()
def init_session_state(model: nn.Module, prefix_ids: torch.Tensor) -> dict[str, Any]:
    """Encode an initial prefix into a serializable cross-session state_bundle."""
    enforce_strict_fp32()
    was_training = model.training
    model.eval()
    if _is_dynamic_wrapper(model):
        bundle = model.encode_prefix(prefix_ids)
        if was_training:
            model.train()
        return bundle

    b, l_p = prefix_ids.shape
    arm = _arm_kind(model)
    step_count = int(l_p)

    if _is_v139_model(model):
        st = model.encode_prefix(prefix_ids)
        bundle = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": step_count,
            "phase_mod_64": step_count % 64,
            "conv_ring": st["conv_ring"].clone(),
            "s_rot": st["s_rot"].clone(),
            "s_delta": st["s_delta"].clone(),
            "layer_states": _clone_same_device(st["layer_states"]),
            "h_l1_last": st["h_l1_last"].clone(),
            "h_l0_last": st["h_l0_last"].clone(),
            "h_stem_last": st["h_stem_last"].clone(),
        }
    elif isinstance(model, _Wave5ParallelIMMDualBaseLM):
        st = model.encode_prefix(prefix_ids)
        bundle: dict[str, Any] = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": step_count,
            "phase_mod_64": step_count % 64,
            "conv_ring": st["conv_ring"].clone(),
            "s_rot": st["s_rot"].clone(),
            "layer_states": _clone_same_device(st["layer_states"]),
            "h_l1_last": st["h_l1_last"].clone(),
            "h_l0_last": st["h_l0_last"].clone(),
            "h_stem_last": st["h_stem_last"].clone(),
        }
    elif isinstance(model, GatedDeltaNetFairLM):
        valid = prefix_ids != PAD_ID
        h = model.emb(prefix_ids) * valid.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
        states: list[torch.Tensor] = []
        for blk in model.blocks:
            h, st = blk(h, valid, init_state=None, eager_reference=False)
            states.append(st.clone())
        bundle = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": step_count,
            "phase_mod_64": step_count % 64,
            "states": states,
            "cur_h": h[:, -1:, :].clone(),
        }
    elif isinstance(model, CausalTFRoPEFairLM):
        valid = prefix_ids != PAD_ID
        h = model.emb(prefix_ids) * valid.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for blk in model.blocks:
            h, kv_c = blk(h, valid, kv_cache=None, pos_offset=0)
            kv_caches.append(tuple(t.clone() for t in kv_c))
        bundle = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": step_count,
            "phase_mod_64": step_count % 64,
            "pos_off": step_count,
            "kv_caches": kv_caches,
            "cur_h": h[:, -1:, :].clone(),
        }
    else:
        raise TypeError(f"Unsupported arm: {type(model).__name__}")

    bundle["o1_state_bytes"] = compute_bundle_o1_bytes(model, bundle)
    if was_training:
        model.train()
    return bundle


def _clone_same_device(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_same_device(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_same_device(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_same_device(v) for k, v in obj.items()}
    return obj


@torch.no_grad()
def advance_session_prefix(
    model: nn.Module,
    state_bundle: dict[str, Any],
    turn_ids: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Advance an existing session state_bundle across new token block turn_ids [B, T]."""
    enforce_strict_fp32()
    was_training = model.training
    model.eval()
    if _is_dynamic_wrapper(model):
        logits, next_bundle = model.advance_session(state_bundle, turn_ids)
        if was_training:
            model.train()
        return logits, next_bundle

    arm = _arm_kind(model)
    if state_bundle["arm"] != arm:
        raise ValueError(f"Bundle arm {state_bundle['arm']} != model arm {arm}")

    b, t_len = turn_ids.shape
    prev_steps = int(state_bundle["step_count"])
    new_steps = prev_steps + int(t_len)

    if _is_v139_model(model):
        logits, next_bundle = model.advance_session(state_bundle, turn_ids)
        next_bundle["model_class"] = type(model).__name__
        next_bundle["phase_mod_64"] = int(next_bundle["step_count"]) % 64
    elif isinstance(model, _Wave5ParallelIMMDualBaseLM):
        valid_tok = turn_ids != PAD_ID
        emb_seq = model.emb(turn_ids) * valid_tok.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)
        conv_ring = state_bundle["conv_ring"]
        x_in = model.stem.ln1(emb_seq * v_f) * v_f
        x_pad = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c1 = model.stem.dw_conv1(x_pad[:, :, 4:]).transpose(1, 2)
        c2 = model.stem.dw_conv2(x_pad[:, :, 2:]).transpose(1, 2)
        c3 = model.stem.dw_conv3(x_pad).transpose(1, 2)
        gate = torch.sigmoid(_fp64_linear(x_in, model.stem.pw_gate))
        h_stem = (emb_seq * v_f + gate * _fp64_linear(F.gelu(c1 + c2 + c3), model.stem.pw_proj)) * v_f
        new_conv_ring = x_pad[:, :, -6:]

        h_l0, new_s_rot = model.l0_rot(h_stem, valid_tok, init_state=state_bundle["s_rot"])
        h_l1, new_layer_states, _ = model._run_l1(
            h_stem,
            valid_tok,
            prefix_states=state_bundle["layer_states"],
            eager_reference=False,
        )
        logits = model._compute_logits(h_l1, h_l0, h_stem)
        next_bundle: dict[str, Any] = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": new_steps,
            "phase_mod_64": new_steps % 64,
            "conv_ring": new_conv_ring.clone(),
            "s_rot": new_s_rot.clone(),
            "layer_states": _clone_same_device(new_layer_states),
            "h_l1_last": h_l1[:, -1, :].clone(),
            "h_l0_last": h_l0[:, -1, :].clone(),
            "h_stem_last": h_stem[:, -1, :].clone(),
        }
    elif isinstance(model, GatedDeltaNetFairLM):
        valid = turn_ids != PAD_ID
        h = model.emb(turn_ids) * valid.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
        new_states: list[torch.Tensor] = []
        for li, blk in enumerate(model.blocks):
            h, st = blk(h, valid, init_state=state_bundle["states"][li], eager_reference=False)
            new_states.append(st.clone())
        logits = _fp64_tied_logits(model.ln_out(h), model.emb.weight, model.lm_scale)
        next_bundle = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": new_steps,
            "phase_mod_64": new_steps % 64,
            "states": new_states,
            "cur_h": h[:, -1:, :].clone(),
        }
    elif isinstance(model, CausalTFRoPEFairLM):
        valid = turn_ids != PAD_ID
        h = model.emb(turn_ids) * valid.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
        pos_off = int(state_bundle["pos_off"])
        new_caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(model.blocks):
            h, kv_c = blk(h, valid, kv_cache=state_bundle["kv_caches"][li], pos_offset=pos_off)
            new_caches.append(tuple(t.clone() for t in kv_c))
        logits = _fp64_tied_logits(model.ln_out(h), model.emb.weight, model.lm_scale)
        next_bundle = {
            "arm": arm,
            "model_class": type(model).__name__,
            "tier_name": str(model.tier_name),
            "batch_size": int(b),
            "step_count": new_steps,
            "phase_mod_64": new_steps % 64,
            "pos_off": pos_off + int(t_len),
            "kv_caches": new_caches,
            "cur_h": h[:, -1:, :].clone(),
        }
    else:
        raise TypeError(f"Unsupported arm: {type(model).__name__}")

    next_bundle["o1_state_bytes"] = compute_bundle_o1_bytes(model, next_bundle)
    if was_training:
        model.train()
    return logits, next_bundle


@torch.no_grad()
def next_token_logits_from_session(model: nn.Module, state_bundle: dict[str, Any]) -> torch.Tensor:
    """Compute exact next-token logits [B, V] directly from loaded state_bundle without re-prefill."""
    enforce_strict_fp32()
    if _is_dynamic_wrapper(model):
        return model.next_token_logits_from_session(state_bundle)
    if _is_v139_model(model):
        return model.next_token_logits_from_session(state_bundle)
    if isinstance(model, _Wave5ParallelIMMDualBaseLM):
        return model._compute_logits(
            state_bundle["h_l1_last"],
            state_bundle["h_l0_last"],
            state_bundle["h_stem_last"],
        )
    if isinstance(model, (GatedDeltaNetFairLM, CausalTFRoPEFairLM)):
        cur_h = state_bundle["cur_h"]
        return _fp64_tied_logits(model.ln_out(cur_h[:, 0, :]), model.emb.weight, model.lm_scale)
    raise TypeError(f"Unsupported arm: {type(model).__name__}")


@torch.no_grad()
def generate_from_session(
    model: nn.Module,
    state_bundle: dict[str, Any],
    prompt_ids: torch.Tensor | None = None,
    max_new_tokens: int = 32,
    eos_token_id: int | None = EOS_ID,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
    return_logits: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Continue autoregressive generation from a persisted state_bundle (+ optional new prompt_ids)."""
    enforce_strict_fp32()
    was_training = model.training
    model.eval()

    cur_bundle = state_bundle
    if prompt_ids is not None and int(prompt_ids.shape[1]) > 0:
        _, cur_bundle = advance_session_prefix(model, cur_bundle, prompt_ids)

    b = int(cur_bundle["batch_size"])
    base = _unwrap_base_model(model)
    dev = (
        cur_bundle["s_rot"].device
        if (isinstance(base, _Wave5ParallelIMMDualBaseLM) or _is_v139_model(base))
        else cur_bundle["cur_h"].device
    )

    generated: list[torch.Tensor] = []
    step_logits_list: list[torch.Tensor] = []
    finished = torch.zeros(b, dtype=torch.bool, device=dev)
    seen_per_row: list[list[int]] = [
        [int(t) for t in prompt_ids[bi].tolist()]
        if (prompt_ids is not None and int(prompt_ids.shape[1]) > 0)
        else []
        for bi in range(b)
    ]
    rep_p = float(repetition_penalty)
    k_val = int(top_k)

    for step_idx in range(int(max_new_tokens)):
        step_logits = next_token_logits_from_session(model, cur_bundle)
        if return_logits:
            step_logits_list.append(step_logits)
        adj_logits = step_logits
        if rep_p > 1.0 or (float(temperature) > 0.0 and k_val > 0 and k_val < int(step_logits.shape[-1])):
            adj_logits = step_logits.clone()
            if rep_p > 1.0:
                for bi in range(b):
                    if seen_per_row[bi]:
                        uniq = sorted(set(seen_per_row[bi][-64:]))
                        idx_t = torch.tensor(uniq, dtype=torch.long, device=dev)
                        vals = adj_logits[bi, idx_t]
                        adj_logits[bi, idx_t] = torch.where(vals > 0.0, vals / rep_p, vals * rep_p)
            if float(temperature) > 0.0 and k_val > 0 and k_val < int(adj_logits.shape[-1]):
                top_vals, _ = torch.topk(adj_logits, k=k_val, dim=-1)
                kth = top_vals[:, -1:].expand_as(adj_logits)
                adj_logits = torch.where(adj_logits >= kth, adj_logits, adj_logits.new_full((), -1e9))
        next_tok = sample_next_token(adj_logits, temperature=temperature, top_p=top_p, generator=generator)
        if eos_token_id is not None:
            next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
            finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
        for bi in range(b):
            seen_per_row[bi].append(int(next_tok[bi, 0].item()))
        generated.append(next_tok)
        if eos_token_id is not None and (not return_logits) and bool(finished.all()):
            break
        if step_idx + 1 < int(max_new_tokens):
            _, cur_bundle = advance_session_prefix(model, cur_bundle, next_tok)

    gen_ids = torch.cat(generated, dim=1) if generated else torch.empty(b, 0, dtype=torch.long, device=dev)
    if was_training:
        model.train()
    if return_logits:
        lg_stack = (
            torch.stack(step_logits_list, dim=1)
            if step_logits_list
            else torch.empty(b, 0, int(model.vocab_size), device=dev)
        )
        return gen_ids, lg_stack, cur_bundle
    return gen_ids, cur_bundle


def _normalize_ext_vocab(ext_vocab: dict[str, Any] | None) -> dict[str, Any] | None:
    if not ext_vocab:
        return None
    piece_map = ext_vocab.get("piece_map")
    e_ext = ext_vocab.get("E_ext")
    b_ext = ext_vocab.get("b_ext")
    if e_ext is None or not piece_map or int(e_ext.shape[0]) == 0:
        return None
    k = int(e_ext.shape[0])
    e_cpu = e_ext.to(device="cpu", dtype=torch.float32).clone().contiguous()
    if b_ext is None:
        b_cpu = torch.zeros(k, dtype=torch.float32)
    else:
        b_cpu = b_ext.to(device="cpu", dtype=torch.float32).clone().contiguous()
    return {
        "E_ext": e_cpu,
        "b_ext": b_cpu,
        "piece_map": [dict(entry) for entry in piece_map],
    }


def save_session(
    model: nn.Module,
    state_bundle: dict[str, Any],
    path: Path | str,
    ext_vocab: dict[str, Any] | None = None,
) -> int:
    """Atomically serialize a bit-exact session state_bundle to disk; return serialized file bytes."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base = _unwrap_base_model(model)
    payload = _clone_cpu_obj(state_bundle)
    payload["schema"] = "imm_v1_38_stage_d_session_v1"
    payload["signed_by_model"] = SIGNED_BY_MODEL
    payload["expected_arm"] = _arm_kind(base)
    payload["expected_tier"] = str(getattr(base, "tier_name", "unknown"))
    raw_ext = ext_vocab if ext_vocab is not None else payload.get("ext_vocab")
    norm_ext = _normalize_ext_vocab(raw_ext)
    if norm_ext is not None:
        payload["ext_vocab"] = norm_ext
    else:
        payload.pop("ext_vocab", None)
    tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_p)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return int(out_p.stat().st_size)


def load_session(model: nn.Module, path: Path | str, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a persisted session state_bundle onto target device and verify arm/tier parity."""
    in_p = Path(path)
    payload = torch.load(in_p, map_location="cpu", weights_only=True)
    base = _unwrap_base_model(model)
    arm = _arm_kind(base)
    if payload.get("arm") != arm:
        raise ValueError(f"Session arm mismatch: file={payload.get('arm')} model={arm}")
    if str(payload.get("tier_name")) != str(getattr(base, "tier_name", "unknown")):
        raise ValueError(
            f"Session tier mismatch: file={payload.get('tier_name')} model={getattr(base, 'tier_name', 'unknown')}"
        )
    return _move_to_device(payload, device)


def wipe_l0_state(state_bundle: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of IMM state_bundle with L0 rotary/stem wiped, preserving L1 cabinet state."""
    wiped = _clone_same_device(state_bundle)
    if wiped.get("arm") in ("IMM-PureLM", "IMM-PureLM-v1.39"):
        wiped["s_rot"] = torch.zeros_like(wiped["s_rot"])
        if "s_delta" in wiped and isinstance(wiped["s_delta"], torch.Tensor):
            wiped["s_delta"] = torch.zeros_like(wiped["s_delta"])
        wiped["conv_ring"] = torch.zeros_like(wiped["conv_ring"])
        wiped["h_l0_last"] = torch.zeros_like(wiped["h_l0_last"])
        wiped["h_stem_last"] = torch.zeros_like(wiped["h_stem_last"])
    elif wiped.get("arm") == "GatedDeltaNet-Fair-LM":
        # Zero fast first half of layers as nearest analogue
        n_half = len(wiped["states"]) // 2
        for idx in range(n_half):
            wiped["states"][idx] = torch.zeros_like(wiped["states"][idx])
    return wiped


def build_stage_d_optimizer(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    fix_l0_ff2_mup: bool = True,
) -> torch.optim.AdamW:
    """Build Stage-D AdamW with 1/m_ff muP fan-in scaling fix on l0_rot.ff2.weight (toggleable for ablation)."""
    opt = build_v138_optimizer(model, lr_base=lr_base, weight_decay=weight_decay)
    if not fix_l0_ff2_mup:
        return opt
    if not (hasattr(model, "l0_rot") and hasattr(model.l0_rot, "ff2")):
        return opt

    ff2_w = model.l0_rot.ff2.weight
    d_model = int(getattr(model, "d_model", 64))
    fan_in = float(ff2_w.shape[1])
    scale_lr = (BASE_S250K_FF_ROT / fan_in) if d_model > 64 else 1.0
    target_lr = float(lr_base) * scale_lr

    for grp in opt.param_groups:
        grp["params"] = [p for p in grp["params"] if p is not ff2_w]
    opt.param_groups = [g for g in opt.param_groups if g["params"]]
    opt.add_param_group({"params": [ff2_w], "lr": target_lr, "weight_decay": float(weight_decay)})
    return opt
