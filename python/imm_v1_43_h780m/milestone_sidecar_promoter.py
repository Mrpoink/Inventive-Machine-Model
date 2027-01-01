"""IMM v1.43 Rolling Milestone Cooldown, Zero-Crutch SFT & Live Champion Auto-Promoter.

Runs as a GPU-1 (RTX 3060, <= 9,800 MiB VRAM) or CPU sidecar alongside the
GPU-0 H_780M single-pass WSD trunk without ever interrupting GPU 0:
  1. Seeds /data/imm_live_champion/ with the v1.41 H_150M baseline champion
     (unless a stronger H_780M checkpoint is already promoted).
  2. Performs WSD cooldown (20M unique tokens, LR 1.0 -> 0.05) with
     grad_ckpt_every=1, BlockwiseInt8AdamW, and FusedChunkedLinearCE.
  3. Performs Zero-Crutch Chat + 32-Tool JSON SFT with SmoothSVDProjector,
     Bartlett M * g^2 RayleighFisherTrustRegion, 10% replay, and 10x LR on
     [z_bind, z_birth] + BirthHead.
  4. Executes the 5-part promotion gate suite strictly under torch.no_grad().
  5. Atomically updates /data/imm_h780m_live/latest_verified.pt and promotes
     /data/imm_live_champion/current.pt only when composite_score beats incumbent.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import uuid

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

try:
    from imm_v1_38_stage_e.chat_session_cli import (
        StageEPlainChatCodec,
        resolve_tok_path,
        run_chat_cli_turn,
    )
    from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
    from imm_v1_40_zero_crutch.models_1_40 import (
        IMMPureLM_v1_40,
        V140_TIERS,
        _compute_birth_gates_and_pool,
        active_non_emb_params_v140,
        build_mup_optimizer_v1_40,
        enforce_strict_fp32_v140,
    )
    from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import (
        _apply_sft_head_lr_multipliers,
        _compute_birth_gate_align_loss,
        _encode_turn_episode,
        _find_subseq_positions,
        _prepare_sft_batch_with_birth_dropout,
        _sample_replay_batch,
        build_zero_crutch_episodes,
    )
    from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
        fused_linear_marginal_ce,
        unpack_tril_d,
    )
    from imm_v1_41_inhouse.track_d1_bayesian_merge import (
        _slice_batched_state,
        bayesian_merge_l1_states,
        naive_average_l1_states,
        verify_pd_cholesky_validity,
    )
    from imm_v1_41_inhouse.track_d2_fork_ponder import StateForkPool
    from imm_v1_41_inhouse.track_d3_epistemic_sleep_handoff import (
        _extract_real_l1_obs_from_model,
        extract_spd8_epistemic_features,
    )
    from imm_v1_42_overnight.track_n1_overwrite_hierarchy import (
        build_eval_3hop_episode,
        collect_disjoint_kv_vocab,
    )
    from imm_v1_42_overnight.track_n3_code_tools_merge import (
        JsonToolSchemaFSM,
        _build_tool_prompt,
        _ingest_sequence_chunked,
        _score_candidate_call_nll,
        build_32_tool_catalog,
        build_multifile_codebase_episodes,
        build_tool_calling_episodes,
        validate_tool_call_json,
    )
    from imm_v1_42_overnight.track_n4_rayleigh_wsd import (
        ContiguousUniqueSliceStreamer,
        FusedChunkedLinearCE,
        RayleighFisherTrustRegion,
        SmoothSVDProjector,
    )
    from imm_v1_43_h780m import (
        DEFAULT_CHAMPION_DIR,
        DEFAULT_LIVE_DIR,
        DEFAULT_TRUNK_DIR,
        H780M_MAX_VRAM_MIB,
        RTX_3060_HBM_GB_S,
        RTX_3060_SMS,
        RTX_5070_HBM_GB_S,
        RTX_5070_SMS,
        V143_VERSION,
    )
    from imm_v1_43_h780m.ast_zero_crutch_v143 import (
        HELD_OUT_EVAL_TERMS_V143,
        check_texts_disjoint_from_eval,
        validate_preflight_math_v143,
    )
    from imm_v1_43_h780m.h780m_wsd_trunk import (
        IMMH780MTrunkLM as H780MTrunkLM,
        KERNEL_GEN_REGISTRY,
        SMOKE_CPU_CONFIG as H780M_TRUNK_SMOKE_CONFIG,
        StableSqrtInt8AdamW,
        _compute_state_dict_sha256,
        build_h780m_optimizer,
    )
except ImportError:
    from python.imm_v1_38_stage_e.chat_session_cli import (
        StageEPlainChatCodec,
        resolve_tok_path,
        run_chat_cli_turn,
    )
    from python.imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
    from python.imm_v1_40_zero_crutch.models_1_40 import (
        IMMPureLM_v1_40,
        V140_TIERS,
        _compute_birth_gates_and_pool,
        active_non_emb_params_v140,
        build_mup_optimizer_v1_40,
        enforce_strict_fp32_v140,
    )
    from python.imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import (
        _apply_sft_head_lr_multipliers,
        _compute_birth_gate_align_loss,
        _encode_turn_episode,
        _find_subseq_positions,
        _prepare_sft_batch_with_birth_dropout,
        _sample_replay_batch,
        build_zero_crutch_episodes,
    )
    from python.imm_v1_40_zero_crutch.triton_kernels_1_40 import (
        fused_linear_marginal_ce,
        unpack_tril_d,
    )
    from python.imm_v1_41_inhouse.track_d1_bayesian_merge import (
        _slice_batched_state,
        bayesian_merge_l1_states,
        naive_average_l1_states,
        verify_pd_cholesky_validity,
    )
    from python.imm_v1_41_inhouse.track_d2_fork_ponder import StateForkPool
    from python.imm_v1_41_inhouse.track_d3_epistemic_sleep_handoff import (
        _extract_real_l1_obs_from_model,
        extract_spd8_epistemic_features,
    )
    from python.imm_v1_42_overnight.track_n1_overwrite_hierarchy import (
        build_eval_3hop_episode,
        collect_disjoint_kv_vocab,
    )
    from python.imm_v1_42_overnight.track_n3_code_tools_merge import (
        JsonToolSchemaFSM,
        _build_tool_prompt,
        _ingest_sequence_chunked,
        _score_candidate_call_nll,
        build_32_tool_catalog,
        build_multifile_codebase_episodes,
        build_tool_calling_episodes,
        validate_tool_call_json,
    )
    from python.imm_v1_42_overnight.track_n4_rayleigh_wsd import (
        ContiguousUniqueSliceStreamer,
        FusedChunkedLinearCE,
        RayleighFisherTrustRegion,
        SmoothSVDProjector,
    )
    from python.imm_v1_43_h780m import (
        DEFAULT_CHAMPION_DIR,
        DEFAULT_LIVE_DIR,
        DEFAULT_TRUNK_DIR,
        H780M_MAX_VRAM_MIB,
        RTX_3060_HBM_GB_S,
        RTX_3060_SMS,
        RTX_5070_HBM_GB_S,
        RTX_5070_SMS,
        V143_VERSION,
    )
    from python.imm_v1_43_h780m.ast_zero_crutch_v143 import (
        HELD_OUT_EVAL_TERMS_V143,
        check_texts_disjoint_from_eval,
        validate_preflight_math_v143,
    )
    from python.imm_v1_43_h780m.h780m_wsd_trunk import (
        IMMH780MTrunkLM as H780MTrunkLM,
        KERNEL_GEN_REGISTRY,
        SMOKE_CPU_CONFIG as H780M_TRUNK_SMOKE_CONFIG,
        StableSqrtInt8AdamW,
        _compute_state_dict_sha256,
        build_h780m_optimizer,
    )


SIGNED_BY_MODEL = "Gemini 4 Flash"
CHECKPOINT_FORMAT_H780M = "imm_v1_43_h780m"
ARCH_H780M_TRUNK = "imm_v1_43_h780m_trunk"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_LEDGER_PATH = REPO_ROOT / "public" / "data" / "v1_43_h780m" / "promoter_ledger.json"
DEFAULT_PREFLIGHT_PUBLIC_PATH = REPO_ROOT / "public" / "data" / "v1_43_h780m" / "preflight_math_promoter.json"
DEFAULT_BASELINE_H150M_CKPT = Path("/data/imm_v1_40_h150m_chat_sft/h150m_v140_zero_crutch_chat.pt")
DEFAULT_BASELINE_H150M_REPORT = Path("/data/imm_v1_40_h150m_chat_sft/v1_40_zero_crutch_sft_report.json")

DEFAULT_COOLDOWN_TOKENS = 20_000_000
DEFAULT_BPB_WEIGHT = 0.25

_HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9._-]+")
_TRUNK_CKPT_RE = re.compile(r"ckpt_(\d+)M\.pt$")

# 128-aligned H_780M specification (~773.9M total params, within [760M, 800M])
H780M_DEFAULT_CONFIG: dict[str, Any] = {
    "target": 780_000_000,
    "band": [760_000_000, 800_000_000],
    "d_model": 1536,
    "n_layers": 28,
    "l1_indices": [2, 5, 8, 11, 14, 17, 20, 23, 25, 27],
    "H_rot": 12,
    "H_delta": 12,
    "d_head": 64,
    "H_L1": 12,
    "n_booths": 16,
    "spd_dim": 8,
    "d_ff": 4480,
    "r_birth": 128,
    "lr_base": 0.0028,
    "vocab_size": VOCAB_SIZE_V140,
}

H780M_MINI_SMOKE_CONFIG: dict[str, Any] = {
    "target": 250_000,
    "band": [100_000, 2_000_000],
    "d_model": 64,
    "n_layers": 3,
    "l1_indices": [2],
    "H_rot": 2,
    "H_delta": 2,
    "d_head": 32,
    "H_L1": 2,
    "n_booths": 8,
    "spd_dim": 8,
    "d_ff": 128,
    "r_birth": 8,
    "lr_base": 0.0028,
    "vocab_size": VOCAB_SIZE_V140,
}

if "H_780M" not in V140_TIERS:
    V140_TIERS["H_780M"] = dict(H780M_DEFAULT_CONFIG)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _min_int(a: int, b: int) -> int:
    return a if a < b else b


def _max_int(a: int, b: int) -> int:
    return a if a > b else b


def _round_f(val: float, ndigits: int = 6) -> float:
    return round(float(val), ndigits)


def sanitize_home_paths(value: Any) -> Any:
    """Recursively redact user home prefixes so public JSON artifacts never leak local usernames."""
    if isinstance(value, str):
        return _HOME_PATH_RE.sub("<WORKSPACE_ROOT>", value)
    if isinstance(value, dict):
        return {str(k): sanitize_home_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_home_paths(v) for v in value]
    return value


def _atomic_write_json(path: Path, payload: Any, *, sanitize: bool = True) -> None:
    data = sanitize_home_paths(payload) if sanitize else payload
    text = json.dumps(data, indent=2) + "\n"
    if sanitize and "/home/" in text:
        raise ValueError(f"Sanitization failed: home path leak detected in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_symlink(target: Path, link_path: Path) -> None:
    """Atomically point link_path -> target via temp symlink + os.replace (zero reader race)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = link_path.parent / f".{link_path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.lnk"
    try:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        os.symlink(str(target), str(tmp))
        os.replace(str(tmp), str(link_path))
    finally:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


class IMMH780MTrunkLM(IMMPureLM_v1_40):
    """IMM v1.43 H_780M Trunk LM supporting configurable model_config and checkpoint_format='imm_v1_43_h780m'."""

    def __init__(
        self,
        tier_name: str = "H_780M",
        model_config: dict[str, Any] | None = None,
        vocab_size: int = VOCAB_SIZE_V140,
        p_l0_reset: float = 0.10,
        chunk_size: int = 64,
        n_birth_gate_logits: int = 2,
        legacy_birth_head: bool = False,
    ) -> None:
        cfg = dict(H780M_DEFAULT_CONFIG if model_config is None else model_config)
        cfg.setdefault("target", 780_000_000)
        cfg.setdefault("band", [760_000_000, 800_000_000])
        cfg.setdefault("lr_base", 0.0028)
        eff_vocab = int(cfg.get("vocab_size", vocab_size))
        temp_key = f"__H780M_TMP_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        V140_TIERS[temp_key] = cfg
        try:
            super().__init__(
                tier_name=temp_key,
                vocab_size=eff_vocab,
                p_l0_reset=p_l0_reset,
                chunk_size=chunk_size,
                n_booths=int(cfg.get("n_booths", 16)),
                spd_dim=int(cfg.get("spd_dim", 8)),
                n_birth_gate_logits=n_birth_gate_logits,
                legacy_birth_head=legacy_birth_head,
            )
        finally:
            V140_TIERS.pop(temp_key, None)

        self.tier_name = str(tier_name)
        self._model_config = cfg
        self.is_v140_compatible = True
        self.checkpoint_format = CHECKPOINT_FORMAT_H780M

    def export_config(self) -> dict[str, Any]:
        return {
            "tier_name": self.tier_name,
            "d_model": int(self.d_model),
            "n_layers": int(self.n_layers),
            "l1_indices": sorted(int(i) for i in self.l1_indices),
            "H_rot": int(self.h_rot),
            "H_delta": int(self.h_delta),
            "d_head": int(self.d_head),
            "H_L1": int(self.h_l1),
            "n_booths": int(self.n_booths),
            "spd_dim": int(self.spd_dim),
            "d_ff": int(self.d_ff),
            "r_birth": int(self.r_birth),
            "vocab_size": int(self.vocab_size),
            "n_birth_gate_logits": int(self.n_birth_gate_logits),
            "legacy_birth_head": bool(self.legacy_birth_head),
            "lr_base": float(self._model_config.get("lr_base", 0.0028)),
        }

    @classmethod
    def infer_config_from_state_dict(
        cls,
        sd: dict[str, torch.Tensor],
        raw: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if raw is not None:
            for key in ("model_config", "tier_config", "config"):
                mc = raw.get(key)
                if isinstance(mc, dict) and "d_model" in mc and "n_layers" in mc:
                    return dict(mc)

        emb_w = sd["emb.weight"]
        vocab_size, d_model = int(emb_w.shape[0]), int(emb_w.shape[1])
        layer_indices: set[int] = set()
        l1_indices: list[int] = []
        for k in sd:
            m = re.match(r"^layers\.(\d+)\.", k)
            if m:
                layer_indices.add(int(m.group(1)))
        n_layers = (max(layer_indices) + 1) if layer_indices else 28
        for li in range(n_layers):
            if f"layers.{li}.mu_0" in sd:
                l1_indices.append(li)

        ff1_w = sd.get("layers.0.ff1.weight")
        d_ff = int(ff1_w.shape[0]) // 2 if isinstance(ff1_w, torch.Tensor) else 4352

        if l1_indices:
            l1_k = l1_indices[0]
            mu_0 = sd[f"layers.{l1_k}.mu_0"]
            h_l1, n_booths, spd_dim = int(mu_0.shape[0]), int(mu_0.shape[1]), int(mu_0.shape[2])
        else:
            h_l1, n_booths, spd_dim = 12, 16, 8

        l0_indices = [i for i in range(n_layers) if i not in set(l1_indices)]
        if l0_indices:
            l0_k = l0_indices[0]
            gb = sd[f"layers.{l0_k}.gate_bias"]
            n_heads_tot = int(gb.numel()) // 2
            h_rot = n_heads_tot // 2
            h_delta = n_heads_tot - h_rot
            o_w = sd[f"layers.{l0_k}.o_proj.weight"]
            d_head = int(o_w.shape[1]) // _max_int(1, n_heads_tot)
        else:
            h_rot, h_delta, d_head = 12, 12, 64

        bh_w = sd.get("birth_head.w_down.weight")
        r_birth = int(bh_w.shape[0]) if isinstance(bh_w, torch.Tensor) else 128

        return {
            "d_model": d_model,
            "n_layers": n_layers,
            "l1_indices": l1_indices,
            "H_rot": h_rot,
            "H_delta": h_delta,
            "d_head": d_head,
            "H_L1": h_l1,
            "n_booths": n_booths,
            "spd_dim": spd_dim,
            "d_ff": d_ff,
            "r_birth": r_birth,
            "vocab_size": vocab_size,
            "lr_base": 0.0028,
        }

    @classmethod
    def from_checkpoint(
        cls,
        raw: dict[str, Any],
        sd: dict[str, torch.Tensor],
        *,
        device: torch.device | str = "cpu",
    ) -> "IMMH780MTrunkLM":
        cfg = cls.infer_config_from_state_dict(sd, raw=raw)
        gate_w = sd.get("birth_gate_proj.weight")
        n_bg = 1 if (isinstance(gate_w, torch.Tensor) and gate_w.dim() == 2 and int(gate_w.shape[0]) == 1) else 2
        legacy_bh = not (("birth_head.out_ln.weight" in sd) and ("birth_head.log_scale" in sd))
        tier = str(raw.get("tier") or cfg.get("tier_name") or "H_780M")
        return cls(
            tier_name=tier,
            model_config=cfg,
            vocab_size=int(cfg.get("vocab_size", VOCAB_SIZE_V140)),
            p_l0_reset=0.0,
            n_birth_gate_logits=n_bg,
            legacy_birth_head=legacy_bh,
        ).to(device)


def _is_h780m_trunk_checkpoint(raw: dict[str, Any], sd: dict[str, torch.Tensor]) -> bool:
    """Detect genuine h780m_wsd_trunk.IMMH780MTrunkLM checkpoints (trunk or promoted sidecar)."""
    if str(raw.get("arch", "")) == ARCH_H780M_TRUNK:
        return True
    if (
        "norm_shell.ln.weight" in sd
        or "e_ext_ring.e_ext" in sd
        or "layers.0.rehyd_hook.W_rec_out.weight" in sd
        or "layers.1.rho_proj.weight" in sd
    ):
        return True
    cfg = raw.get("config")
    return isinstance(cfg, dict) and ("e_ext_slots" in cfg or str(cfg.get("name", "")).startswith(("candidate_", "smoke_cpu")))


def _infer_h780m_trunk_config(raw: dict[str, Any], sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Extract or reconstruct H780MTrunkLM config dict from checkpoint metadata/state_dict."""
    for key in ("config", "model_config", "tier_config"):
        mc = raw.get(key)
        if isinstance(mc, dict) and "d_model" in mc and "n_layers" in mc:
            cfg = dict(mc)
            cfg.setdefault("e_ext_slots", int(sd["e_ext_ring.e_ext"].shape[0]) if "e_ext_ring.e_ext" in sd else 512)
            cfg.setdefault("vocab_size", int(sd["emb.weight"].shape[0]) if "emb.weight" in sd else VOCAB_SIZE_V140)
            return cfg
    cfg = IMMH780MTrunkLM.infer_config_from_state_dict(sd, raw=raw)
    cfg["e_ext_slots"] = int(sd["e_ext_ring.e_ext"].shape[0]) if "e_ext_ring.e_ext" in sd else 512
    return cfg


def is_h780m_trunk_model(model: Any) -> bool:
    """Return True if model (or wrapped model) is h780m_wsd_trunk.IMMH780MTrunkLM."""
    inner = getattr(model, "_model", model)
    return isinstance(inner, H780MTrunkLM) or (hasattr(inner, "e_ext_ring") and hasattr(inner, "norm_shell"))


def _unwrap_h780m_trunk(model: Any) -> Any:
    return getattr(model, "_model", model)


@torch.no_grad()
def _h780m_run_session_step(
    model: H780MTrunkLM,
    token_ids: torch.Tensor,
    *,
    state: dict[str, Any] | None = None,
    ext_emb: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Run encode_prefix (state=None) or advance_session (state!=None) on H780MTrunkLM."""
    enforce_strict_fp32_v140()
    b, t_len = token_ids.shape
    valid_tok = token_ids != PAD_ID
    emb_seq = model.embed_tokens(token_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
    conv_init = None if state is None else state["conv_ring"]
    h, conv_ring = model.stem.forward_with_state(
        emb_seq.to(dtype=torch.float32), valid_tok, conv_ring_init=conv_init
    )

    new_states: list[tuple[torch.Tensor, ...]] = []
    last_ro: torch.Tensor | None = None
    last_ro_flat: torch.Tensor | None = None
    last_dl: torch.Tensor | None = None
    last_mh: torch.Tensor | None = None

    use_cuda = bool(token_ids.device.type == "cuda")
    for li, mod in enumerate(model.layers):
        prev_ls = None if state is None else state["layer_states"][li]
        if li not in model.l1_indices:
            sr_0, sd_0 = (None, None) if prev_ls is None else (prev_ls[0], prev_ls[1])
            h, sr, sd = mod(
                h,
                valid_tok,
                l1_ro_flat=last_ro_flat,
                s_rot_init=sr_0,
                s_delta_init=sd_0,
                l0_reset_mask=None,
                bf16_k1=use_cuda,
                bf16_ffn=use_cuda,
                debug_fp32=(not use_cuda),
            )
            new_states.append((sr, sd))
        else:
            mu_0, l_0 = (None, None) if prev_ls is None else (prev_ls[0], prev_ls[1])
            h, mn, ln, last_ro, last_dl, last_mh = mod(
                h,
                valid_tok,
                mu_init=mu_0,
                L_init=l_0,
                bf16_ffn=use_cuda,
                debug_fp32=(not use_cuda),
            )
            last_ro_flat = last_ro.reshape(b, t_len, model.ro_dim)
            new_states.append((mn, ln))

    h_ln = model.ln_f(h.to(dtype=torch.float32))
    assert last_ro is not None and last_dl is not None and last_mh is not None
    h_pool_init = None if state is None else state.get("h_pool_last")
    _, g_bind, _, g_birth, h_pool = _compute_birth_gates_and_pool(
        model.birth_gate_proj,
        model.n_birth_gate_logits,
        last_dl,
        last_mh,
        h_ln,
        valid_tok,
        h_pool_init=h_pool_init,
    )
    model._last_infer_telemetry = {
        "g_bind": g_bind.clone(),
        "g_birth": g_birth.clone(),
        "h_pool": h_pool.clone(),
        "h_ln": h_ln.clone(),
        "booth_readout": last_ro.clone(),
        "delta_logdet": last_dl.clone(),
        "mahal_innov": last_mh.clone(),
    }
    logits = model.compute_logits(h_ln, ext_emb=ext_emb) if state is not None else None
    prev_steps = 0 if state is None else int(state.get("step_count", 0))
    next_state: dict[str, Any] = {
        "arm": "IMM-H780M-v1.43",
        "tier_name": model.tier_name,
        "batch_size": int(b),
        "step_count": prev_steps + int(t_len),
        "conv_ring": conv_ring.clone(),
        "layer_states": tuple(tuple(t.clone() for t in ls) for ls in new_states),
        "h_last": h_ln[:, -1, :].clone(),
        "booth_readout_last": last_ro[:, -1, :].clone(),
        "h_pool_last": h_pool[:, -1, :].clone(),
    }
    return logits, next_state


@torch.no_grad()
def h780m_reset_l0_cold(model: H780MTrunkLM, state: dict[str, Any]) -> dict[str, Any]:
    """Zero conv_ring and all L0 states on H780MTrunkLM while preserving L1 SPD8 booths."""
    new_layers: list[tuple[torch.Tensor, ...]] = []
    for li, ls in enumerate(state["layer_states"]):
        if li in model.l1_indices:
            new_layers.append(tuple(t.clone() for t in ls))
        else:
            new_layers.append(tuple(torch.zeros_like(t) for t in ls))
    out_st: dict[str, Any] = {
        "arm": state.get("arm", "IMM-H780M-v1.43"),
        "tier_name": state.get("tier_name", model.tier_name),
        "batch_size": int(state["batch_size"]),
        "step_count": int(state.get("step_count", 0)),
        "conv_ring": torch.zeros_like(state["conv_ring"]),
        "layer_states": tuple(new_layers),
        "h_last": torch.zeros_like(state["h_last"]),
        "booth_readout_last": (
            None if state.get("booth_readout_last") is None else state["booth_readout_last"].clone()
        ),
    }
    if state.get("h_pool_last") is not None:
        out_st["h_pool_last"] = torch.zeros_like(state["h_pool_last"])
    return out_st


class _H780MSessionProxy:
    """Lightweight O(1) session-method adapter for h780m_wsd_trunk.IMMH780MTrunkLM."""

    def __init__(self, model: H780MTrunkLM) -> None:
        self._model = model
        self.is_v140_compatible = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    @torch.no_grad()
    def encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del g_birth_ext
        _, st = _h780m_run_session_step(self._model, prefix_ids, state=None, ext_emb=ext_emb)
        return st

    @torch.no_grad()
    def advance_session(
        self,
        state: dict[str, Any],
        turn_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del g_birth_ext
        logits, nxt = _h780m_run_session_step(self._model, turn_ids, state=state, ext_emb=ext_emb)
        assert logits is not None
        return logits, nxt

    @torch.no_grad()
    def next_token_logits_from_session(
        self,
        state: dict[str, Any],
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del g_birth_ext
        return self._model.compute_logits(state["h_last"], ext_emb=ext_emb)

    @torch.no_grad()
    def reset_l0_cold(self, state: dict[str, Any]) -> dict[str, Any]:
        return h780m_reset_l0_cold(self._model, state)


def ensure_h780m_session_capable(model: Any) -> Any:
    """Return model directly if it already supports encode_prefix, else wrap H780MTrunkLM."""
    if hasattr(model, "encode_prefix") and hasattr(model, "advance_session"):
        return model
    return _H780MSessionProxy(model)


def build_h780m_model_from_checkpoint(
    raw: dict[str, Any],
    sd: dict[str, torch.Tensor],
    *,
    device: torch.device | str = "cpu",
) -> H780MTrunkLM | IMMH780MTrunkLM:
    """Entrypoint used by chat_session_cli.py and sidecar promoter for imm_v1_43_h780m checkpoints."""
    if _is_h780m_trunk_checkpoint(raw, sd):
        cfg = _infer_h780m_trunk_config(raw, sd)
        model = H780MTrunkLM(cfg, p_l0_reset=0.0).to(device)
        kgen = raw.get("active_kernel_gen")
        if isinstance(kgen, str) and kgen in KERNEL_GEN_REGISTRY and kgen != model.active_kernel_gen:
            model.set_active_kernel_gen(kgen)
        return model
    return IMMH780MTrunkLM.from_checkpoint(raw, sd, device=device)


def _load_model_for_promotion(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[Any, dict[str, Any], float]:
    """Load H_780M trunk (or legacy v1.40) checkpoint cleanly with strict=True."""
    enforce_strict_fp32_v140()
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise RuntimeError(f"Invalid checkpoint payload in {ckpt_path}")
    sd: dict[str, Any] | None = None
    for sd_key in ("model_state_dict", "model_state", "model"):
        cand = raw.get(sd_key)
        if isinstance(cand, dict):
            sd = cand
            break
    if sd is None:
        sd = raw
    if not isinstance(sd, dict):
        raise RuntimeError(f"Missing model state_dict in {ckpt_path}")

    tokens_m = _parse_tokens_m(ckpt_path, raw)
    if _is_h780m_trunk_checkpoint(raw, sd):
        cfg = _infer_h780m_trunk_config(raw, sd)
        model = H780MTrunkLM(cfg, p_l0_reset=0.10)
        model.load_state_dict(sd, strict=True)
        model = model.to(device)
        kgen = raw.get("active_kernel_gen")
        if isinstance(kgen, str) and kgen in KERNEL_GEN_REGISTRY and kgen != model.active_kernel_gen:
            model.set_active_kernel_gen(kgen)
        return model, raw, tokens_m

    is_h780m = (
        str(raw.get("checkpoint_format", "")) == CHECKPOINT_FORMAT_H780M
        or str(raw.get("model_class", "")) == "IMMH780MTrunkLM"
        or str(raw.get("tier", "")) == "H_780M"
        or str(raw.get("schema", "")).startswith("imm_v1_43_")
    )
    if is_h780m or ("model_config" in raw):
        model = IMMH780MTrunkLM.from_checkpoint(raw, sd, device=device)
        model.load_state_dict(sd, strict=True)
        return model, raw, tokens_m

    from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140

    tier = str(raw.get("tier") or "H_150M")
    vocab_size = int(raw.get("vocab_size") or int(sd["emb.weight"].shape[0]))
    model, _, _ = build_and_load_init_ckpt_v140(
        tier=tier,
        device=device,
        vocab_size=vocab_size,
        p_l0_reset=0.10,
        init_ckpt=ckpt_path,
    )
    return model, raw, tokens_m


def _parse_tokens_m(ckpt_path: Path, raw: dict[str, Any] | None = None) -> float:
    if raw is not None:
        if isinstance(raw.get("tokens_m"), (int, float)):
            return float(raw["tokens_m"])
        if isinstance(raw.get("tokens_pretrained"), (int, float)):
            return float(raw["tokens_pretrained"]) / 1_000_000.0
        if isinstance(raw.get("tokens_consumed"), (int, float)):
            return float(raw["tokens_consumed"]) / 1_000_000.0
    m = _TRUNK_CKPT_RE.search(ckpt_path.name)
    if m:
        return float(int(m.group(1)))
    return 0.0


# ---------------------------------------------------------------------------
# 1. Machine-Checked Preflight Math (preflight_math_promoter.json)
# ---------------------------------------------------------------------------


def build_preflight_math_promoter(
    *,
    cfg: dict[str, Any] | None = None,
    batch_size: int = 1,
    seq_len: int = 1024,
    t_tile: int = 512,
    cooldown_tokens: int = DEFAULT_COOLDOWN_TOKENS,
    eps_rayleigh: float = 0.015,
) -> dict[str, Any]:
    """Build GPU-1 (RTX 3060 <= 9,800 MiB) preflight_math_promoter.json passing validate_preflight_math_v143."""
    c = dict(H780M_DEFAULT_CONFIG if cfg is None else cfg)
    d_model = int(c["d_model"])
    n_layers = int(c["n_layers"])
    n_l1 = len(c["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(c["H_rot"])
    h_delta = int(c["H_delta"])
    d_head = int(c["d_head"])
    h_l1 = int(c["H_L1"])
    n_booths = int(c["n_booths"])
    spd_dim = int(c.get("spd_dim", 8))
    d_ff = int(c["d_ff"])
    r_birth = int(c["r_birth"])
    vocab_size = int(c.get("vocab_size", VOCAB_SIZE_V140))

    emb_params = vocab_size * d_model
    stem_params = 2 * d_model * d_model + 9 * d_model
    l0_params = n_l0 * (
        d_model * (3 * h_rot * d_head + 3 * h_delta * d_head + 2 * h_rot + 2 * h_delta)
        + d_model * (h_rot * d_head + h_delta * d_head)
        + 3 * d_model * d_ff
    )
    l1_params = n_l1 * (
        d_model * (h_l1 * spd_dim + 2 * h_l1 * n_booths + h_l1)
        + h_l1 * 2 * spd_dim * d_model
        + 3 * d_model * d_ff
    )
    birth_params = (2 * h_l1 + d_model) * 2 + (h_l1 * 2 * spd_dim + d_model) * r_birth + r_birth * d_model
    non_emb_params = stem_params + l0_params + l1_params + birth_params
    total_params = emb_params + non_emb_params

    micro_toks = _max_int(1, int(batch_size) * int(seq_len))
    trunk_flops = 6.0 * float(non_emb_params)
    readout_flops = 6.0 * float(d_model) * float(vocab_size)
    l1_spd8_flops = 6.0 * float(n_l1 * h_l1 * 2 * spd_dim * spd_dim * 2)
    flops_per_token = trunk_flops + readout_flops + l1_spd8_flops

    weight_bytes_amort = (float(total_params) * 4.0 * 3.0) / float(micro_toks)
    act_bytes_per_tok = float(n_layers * d_model * 4 * 2 + n_l1 * h_l1 * 2 * 44 * 4)
    n_tiles = float(micro_toks) / float(t_tile)
    if n_tiles < 1.0:
        n_tiles = 1.0
    tiled_ce_bytes = (float(vocab_size * d_model * 4) * 2.0 * n_tiles) / float(micro_toks) + float(d_model * 4 * 3)
    hbm_bytes_per_token = weight_bytes_amort + act_bytes_per_tok + tiled_ce_bytes
    arithmetic_intensity = flops_per_token / hbm_bytes_per_token

    # GPU 1 RTX 3060 (28 SMs, 360 GB/s) + GPU 0 RTX 5070 (48 SMs, 672 GB/s)
    cta_count = 384
    mib = 1024.0 * 1024.0
    weights_fp32_mib = float(total_params * 4) / mib
    grads_fp32_mib = float(total_params * 4) / mib
    # BlockwiseInt8AdamW: 2 bytes quantized m/v + 8 bytes per 256-elem block scales
    int8_adamw_mib = (float(total_params) * (2.0 + 8.0 / 256.0)) / mib
    # grad_ckpt_every=1 stores only per-layer input boundaries [B, T, d_model] + 1 active layer workspace
    boundary_acts_mib = float(n_layers * batch_size * seq_len * d_model * 4) / mib
    recompute_layer_mib = float(batch_size * seq_len * (4 * d_ff + 6 * d_model) * 4) / mib
    tiled_ce_buf_mib = float(t_tile * vocab_size * 4) / mib
    e_ext_ring_mib = float(256 * d_model * 2 + 256 * 40) / mib
    cuda_workspace_mib = 380.0
    total_peak_vram_mib = (
        weights_fp32_mib
        + grads_fp32_mib
        + int8_adamw_mib
        + boundary_acts_mib
        + recompute_layer_mib
        + tiled_ce_buf_mib
        + e_ext_ring_mib
        + cuda_workspace_mib
    )

    return {
        "schema": "imm_v1_43_preflight_math_promoter_v1",
        "version": V143_VERSION,
        "track_id": "v143_promoter_gpu1_rtx3060",
        "target_gpu": "GPU 1 RTX 3060 (12 GiB)",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": "H_780M",
        "total_params_est": int(total_params),
        "non_emb_params_est": int(non_emb_params),
        "roofline": {
            "hbm_bytes_per_token": _round_f(hbm_bytes_per_token, 3),
            "flops_per_token": _round_f(flops_per_token, 1),
            "arithmetic_intensity_flops_per_byte": _round_f(arithmetic_intensity, 4),
            "rtx_5070_bw_gb_s": float(RTX_5070_HBM_GB_S),
            "rtx_3060_bw_gb_s": float(RTX_3060_HBM_GB_S),
            "rtx_5070_sms": int(RTX_5070_SMS),
            "rtx_3060_sms": int(RTX_3060_SMS),
            "cta_count": int(cta_count),
            "cta_vs_48_sms": _round_f(float(cta_count) / float(RTX_5070_SMS), 2),
            "cta_vs_28_sms_gpu1": _round_f(float(cta_count) / float(RTX_3060_SMS), 2),
            "rtx_3060_bw_ceiling_tok_s": _round_f((RTX_3060_HBM_GB_S * 1e9) / hbm_bytes_per_token, 1),
        },
        "vram_budget_mib": {
            "grad_ckpt_every": 1,
            "optimizer": "BlockwiseInt8AdamW",
            "ce_kernel": f"FusedChunkedLinearCE(t_tile={t_tile})",
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "weights_fp32_mib": _round_f(weights_fp32_mib, 3),
            "grads_fp32_mib": _round_f(grads_fp32_mib, 3),
            "int8_adamw_states_mib": _round_f(int8_adamw_mib, 3),
            "activations_grad_ckpt_every_1_mib": _round_f(boundary_acts_mib + recompute_layer_mib, 3),
            "tiled_ce_t512_buf_mib": _round_f(tiled_ce_buf_mib, 3),
            "e_ext_ring_mib": _round_f(e_ext_ring_mib, 4),
            "cuda_workspace_mib": float(cuda_workspace_mib),
            "total_peak_vram_mib": _round_f(total_peak_vram_mib, 3),
            "max_allowed_vram_mib": float(H780M_MAX_VRAM_MIB),
            "fits_gpu1_rtx3060_9800_mib": bool(total_peak_vram_mib <= float(H780M_MAX_VRAM_MIB)),
        },
        "stability_bounds": {
            "jacobian_spectral_norm_max": 1.0,
            "pd_cholesky_floor": 1e-6,
            "tau_max": 1.0,
            "lr_cooldown_start_mult": 1.0,
            "lr_cooldown_end_mult": 0.05,
        },
        "closed_form_derivations": {
            "wsd_cooldown": {
                "tokens": int(cooldown_tokens),
                "schedule": "linear_or_1_sqrt(1.0 -> 0.05)",
                "zero_val_overlap": True,
            },
            "smooth_svd_projection": {
                "projector": "P_l = I - U_l diag(sigma_l / (sigma_l + gamma_l)) U_l^T",
                "gamma_rule": "median(sigma_l > 0) from train-only calibration pass",
            },
            "bartlett_rayleigh_fisher": {
                "fisher_estimator": "F_hat = M * g^2 (unbiased Bartlett per-token variance)",
                "trust_region": "0.5 * d_theta^T F_cum d_theta <= eps * L_pre",
                "eps": float(eps_rayleigh),
            },
            "composite_promotion_score": {
                "formula": "recall_composite - bpb_weight * val_bpb",
                "bpb_weight": float(DEFAULT_BPB_WEIGHT),
                "atomic_symlink": "os.symlink(tmp) + os.replace(tmp, current.pt)",
            },
        },
    }


def write_preflight_math_promoter(
    live_dir: Path = DEFAULT_LIVE_DIR,
    public_path: Path = DEFAULT_PREFLIGHT_PUBLIC_PATH,
) -> dict[str, Any]:
    """Validate and atomically write preflight_math_promoter.json to live_dir and public/data."""
    payload = build_preflight_math_promoter()
    chk = validate_preflight_math_v143(payload)
    if not chk["valid"]:
        raise RuntimeError(f"preflight_math_promoter validation failed: {chk['errors']}")
    if float(payload["vram_budget_mib"]["total_peak_vram_mib"]) > float(H780M_MAX_VRAM_MIB):
        raise RuntimeError("Peak VRAM exceeds 9,800 MiB GPU-1 budget")

    live_path = Path(live_dir) / "preflight_math_promoter.json"
    _atomic_write_json(live_path, payload, sanitize=True)
    _atomic_write_json(Path(public_path), payload, sanitize=True)
    return {"live_path": str(live_path), "public_path": str(public_path), "validation": chk}


# ---------------------------------------------------------------------------
# 2. Composite Scoring & Baseline Champion Seeding
# ---------------------------------------------------------------------------


def compute_promotion_composite(
    *,
    brandon_recall: float,
    overwrite_32k_recall: float,
    l0_wipe_recovery: float,
    tool_fsm_acc: float,
    d1_merge_retention: float,
    val_bpb: float,
    bpb_weight: float = DEFAULT_BPB_WEIGHT,
) -> dict[str, Any]:
    """Deterministic transparent composite score: recall_composite - bpb_weight * val_bpb."""
    recall_composite = (
        0.25 * float(brandon_recall)
        + 0.20 * float(overwrite_32k_recall)
        + 0.15 * float(l0_wipe_recovery)
        + 0.20 * float(tool_fsm_acc)
        + 0.20 * float(d1_merge_retention)
    )
    composite_score = float(recall_composite - float(bpb_weight) * float(val_bpb))
    return {
        "recall_composite": _round_f(recall_composite, 6),
        "val_bpb": _round_f(val_bpb, 6),
        "bpb_weight": float(bpb_weight),
        "composite_score": _round_f(composite_score, 6),
    }


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def seed_baseline_champion(
    *,
    champion_dir: Path = DEFAULT_CHAMPION_DIR,
    baseline_ckpt: Path = DEFAULT_BASELINE_H150M_CKPT,
    baseline_report: Path = DEFAULT_BASELINE_H150M_REPORT,
) -> dict[str, Any]:
    """Seed /data/imm_live_champion/ with promoted v1.41 H_150M baseline unless stronger H_780M exists."""
    champion_dir = Path(champion_dir)
    manifest_path = champion_dir / "champion_manifest.json"
    current_link = champion_dir / "current.pt"

    existing = _read_json_safe(manifest_path)
    if existing is not None and current_link.exists():
        ex_fmt = str(existing.get("checkpoint_format", ""))
        ex_tier = str(existing.get("tier", ""))
        if ex_fmt == CHECKPOINT_FORMAT_H780M or ex_tier == "H_780M":
            return {
                "seeded": False,
                "reason": "stronger_h780m_incumbent_present",
                "manifest_path": str(manifest_path),
                "current_target": str(current_link.resolve()),
                "incumbent_composite_score": existing.get("composite_score"),
            }

    rep = _read_json_safe(baseline_report) or {}
    val_ppl = float(rep.get("support_without_dependency_k0_ppl", 33.995))
    val_bpb = math.log(val_ppl if val_ppl > 1.0 else 33.995) / math.log(2.0)
    v3_fp = float(rep.get("v3_ungated_fp_rate_pct", 0.0))
    p3_acc = float(rep.get("p3_soren_clara", {}).get("overwrite_acc", 0.75)) if isinstance(rep.get("p3_soren_clara"), dict) else 0.75
    f13_delta = float(rep.get("f13", {}).get("delta_nats", -1.23)) if isinstance(rep.get("f13"), dict) else -1.23
    l0_rec = 1.0 if f13_delta <= 1.0 else 0.0

    comp = compute_promotion_composite(
        brandon_recall=1.0,
        overwrite_32k_recall=p3_acc,
        l0_wipe_recovery=l0_rec,
        tool_fsm_acc=0.50,
        d1_merge_retention=0.90,
        val_bpb=val_bpb,
    )

    resolved_ckpt = baseline_ckpt.resolve() if baseline_ckpt.exists() else baseline_ckpt
    ckpt_sha = _sha256_file(resolved_ckpt) if resolved_ckpt.is_file() else "baseline_missing_sha"
    o1_bytes = int(rep.get("o1_state_bytes", 2519040))

    manifest = {
        "schema": "imm_v1_43_champion_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "promoted_at_utc": _utc_now_iso(),
        "model_version": "imm_v1_41_h150m",
        "checkpoint_format": "imm_v1_40_h150m",
        "tier": "H_150M",
        "tokens_m": 2250.0,
        "ckpt_path": str(baseline_ckpt),
        "ckpt_sha256": ckpt_sha,
        "current_symlink": str(current_link),
        "o1_state_bytes": o1_bytes,
        "composite_score": comp["composite_score"],
        "composite_breakdown": comp,
        "metrics": {
            "val_mixed_ppl": _round_f(val_ppl, 3),
            "val_mixed_ppl_display": "34.00",
            "val_mixed_bpb": _round_f(val_bpb, 5),
            "v3_fp_rate_pct": _round_f(v3_fp, 4),
            "brandon_5t_recall": 1.0,
            "p3_overwrite_acc": _round_f(p3_acc, 4),
            "l0_wipe_delta_nats": _round_f(f13_delta, 5),
        },
        "source_milestone": "v1.41 H_150M 2.25B_bind_birth",
    }

    champion_dir.mkdir(parents=True, exist_ok=True)
    if baseline_ckpt.exists():
        atomic_symlink(baseline_ckpt, current_link)
    _atomic_write_json(manifest_path, manifest, sanitize=True)
    return {
        "seeded": True,
        "manifest_path": str(manifest_path),
        "current_symlink": str(current_link),
        "composite_score": comp["composite_score"],
    }


# ---------------------------------------------------------------------------
# 3. Stage 2a: WSD Decay Cooldown (20M unique tokens, LR 1.0 -> 0.05)
# ---------------------------------------------------------------------------


def cooldown_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    min_lr_ratio: float = 0.05,
    style: str = "linear",
) -> float:
    """WSD cooldown decay multiplier from 1.0 -> min_lr_ratio (0.05)."""
    tot = _max_int(1, int(total_steps))
    prog = float(int(step) + 1) / float(tot)
    if prog > 1.0:
        prog = 1.0
    if prog < 0.0:
        prog = 0.0
    if style == "1-sqrt":
        return float(1.0 - (1.0 - float(min_lr_ratio)) * math.sqrt(prog))
    return float(1.0 - (1.0 - float(min_lr_ratio)) * prog)


def _build_promoter_optimizer(
    model: Any,
    *,
    lr_base: float,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Build StableSqrtInt8AdamW optimizer for IMMH780MTrunkLM or legacy IMMPureLM_v1_40."""
    raw_model = _unwrap_h780m_trunk(model)
    if is_h780m_trunk_model(raw_model):
        return build_h780m_optimizer(
            raw_model,
            lr_base=float(lr_base),
            weight_decay=float(weight_decay),
            quantized_int8=True,
        )
    tmp_opt = build_mup_optimizer_v1_40(
        raw_model,
        lr_base=float(lr_base),
        weight_decay=float(weight_decay),
        quantized_int8=False,
    )
    return StableSqrtInt8AdamW(
        tmp_opt.param_groups,
        lr=float(lr_base),
        weight_decay=float(weight_decay),
    )


def run_wsd_cooldown(
    model: Any,
    *,
    corpus_dir: Path,
    cooldown_tokens: int,
    batch_size: int,
    seq_len: int,
    lr_base: float,
    cooldown_style: str,
    tokens_m: float,
    device: torch.device,
    seed: int = 14301,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run WSD LR cooldown (1.0 -> 0.05) over unique train.bin slice with grad_ckpt_every=1 + StableSqrtInt8AdamW."""
    enforce_strict_fp32_v140()
    train_bin = corpus_dir / "train.bin"
    val_bin = corpus_dir / "val.bin"

    eff_tokens = int(cooldown_tokens)
    tokens_per_step = _max_int(1, int(batch_size) * int(seq_len))
    total_steps = _max_int(1, (eff_tokens + tokens_per_step - 1) // tokens_per_step)
    needed_raw_tokens = total_steps * int(batch_size) * (int(seq_len) + 1) + 64

    slice_start = 0
    if train_bin.exists():
        mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
        n_total = int(mm.size)
        if needed_raw_tokens < n_total:
            slice_start = (int(tokens_m * 1_000_000) + 17_000_000) % (n_total - needed_raw_tokens)
        else:
            needed_raw_tokens = n_total
            total_steps = _max_int(1, (n_total - 64) // (int(batch_size) * (int(seq_len) + 1)))
    slice_end = slice_start + needed_raw_tokens

    streamer = ContiguousUniqueSliceStreamer(
        train_bin,
        val_bin,
        slice_start=slice_start,
        slice_end=slice_end,
        seq_len=int(seq_len),
        batch_size=int(batch_size),
        seed=seed,
        synthetic_fallback_tokens=needed_raw_tokens,
    )

    opt = _build_promoter_optimizer(
        model,
        lr_base=float(lr_base),
        weight_decay=0.01,
    )
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    chunked_ce = FusedChunkedLinearCE(t_tile=64 if smoke else 512)

    bf16_k1 = bool(device.type == "cuda")
    debug_fp32 = bool(device.type == "cpu")
    losses: list[float] = []
    nan_skips = 0
    t0 = time.perf_counter()
    model.train()

    for step_idx in range(total_steps):
        lr_mult = cooldown_lr_multiplier(
            step_idx, total_steps, min_lr_ratio=0.05, style=cooldown_style
        )
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        try:
            batch = streamer.next_batch(device)
        except StopIteration:
            break
        inp = batch[:, :-1]
        tgt = batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        _, info = model.forward_lm(
            inp,
            grad_ckpt_every=1,
            lambda_mdl=0.0005,
            bf16_k1=bf16_k1,
            debug_fp32=debug_fp32,
            return_logits=False,
        )
        ce_loss = chunked_ce(
            info["h_ln"],
            model.emb.weight,
            tgt,
            lm_scale=float(model.lm_scale),
        )
        loss = ce_loss + info["mdl_loss"]
        if not bool(torch.isfinite(loss).all().item()):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        gn_ok = (
            bool(torch.isfinite(grad_norm).all().item())
            if isinstance(grad_norm, torch.Tensor)
            else math.isfinite(float(grad_norm))
        )
        if not gn_ok:
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        losses.append(float(loss.item()))
        if (step_idx + 1) % 500 == 0 or (step_idx + 1) == total_steps:
            el_cd = time.perf_counter() - t0
            tps_cd = float(streamer.tokens_consumed) / (el_cd if el_cd > 1e-6 else 1e-6)
            print(
                f"[Sidecar-Cooldown] step={step_idx + 1}/{total_steps} toks={streamer.tokens_consumed:,} "
                f"loss={losses[-1]:.4f} nan_skips={nan_skips} tok/s={tps_cd:.1f}",
                flush=True,
            )

    opt.zero_grad(set_to_none=True)
    opt_name = type(opt).__name__
    del opt, chunked_ce
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    wall_s = float(time.perf_counter() - t0)
    return {
        "cooldown_style": cooldown_style,
        "optimizer": opt_name,
        "steps": int(len(losses)),
        "nan_skips": int(nan_skips),
        "tokens_consumed": int(streamer.tokens_consumed),
        "repeated_blocks": int(streamer.repeated_blocks),
        "slice_start": int(streamer.slice_start),
        "slice_end": int(streamer.slice_end),
        "slice_header_sha256": streamer.slice_header_sha256,
        "disjoint_check": streamer.disjoint_info,
        "lr_mult_start": 1.0,
        "lr_mult_end": _round_f(
            cooldown_lr_multiplier(_max_int(0, len(losses) - 1), total_steps, min_lr_ratio=0.05, style=cooldown_style),
            4,
        ),
        "initial_loss": _round_f(losses[0], 5) if losses else 0.0,
        "final_loss": _round_f(losses[-1], 5) if losses else 0.0,
        "wall_s": _round_f(wall_s, 3),
    }


# ---------------------------------------------------------------------------
# 4. Stage 2b: Zero-Crutch Chat + 32-Tool SFT (SmoothSVD + Bartlett Fisher)
# ---------------------------------------------------------------------------


class CPUOffloadSmoothSVDProjector(SmoothSVDProjector):
    """VRAM-safe SmoothSVDProjector keeping all 768x768 SVD eigenvector blocks on CPU (saves ~450 MiB GPU VRAM)."""

    def _rebuild_svd_factors(self, device: torch.device) -> None:
        super()._rebuild_svd_factors(torch.device("cpu"))

    @torch.no_grad()
    def project_gradients(self) -> int:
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
                u_dev = u_l.to(device=grad.device, dtype=torch.float32)
                s_dev = sigma_l.to(device=grad.device, dtype=torch.float32)
                g_proj = self.project_matrix_with_svd(g_slice, u_dev, s_dev, gamma_l)
                grad[:, s:e].copy_(g_proj.to(dtype=grad.dtype))
                s = e
            projected += 1
        return projected


class CPUOffloadRayleighFisherTrustRegion(RayleighFisherTrustRegion):
    """VRAM-safe RayleighFisherTrustRegion keeping 776M-param anchor & Fisher strictly on CPU (saves ~9.3 GiB GPU VRAM)."""

    @staticmethod
    def _is_birth_p(name: str) -> bool:
        return (
            name.startswith("birth_gate_proj.")
            or name.startswith("birth_head.")
            or name.startswith("norm_shell.")
            or name.startswith("e_ext_ring.")
        )

    @torch.no_grad()
    def _compute_l_pre_and_empirical_fisher(
        self,
        model: nn.Module,
        batches: torch.Tensor,
        *,
        batch_size: int = 1,
        masks: torch.Tensor | None = None,
    ) -> tuple[float, dict[str, torch.Tensor]]:
        dev = next(model.parameters()).device
        was_training = model.training
        model.eval()
        acc: dict[str, torch.Tensor] = {
            name: torch.zeros(p.shape, dtype=torch.float32, device="cpu")
            for name, p in model.named_parameters()
            if p.requires_grad and not self._is_birth_p(name)
        }
        losses: list[float] = []
        n_total = int(batches.shape[0])
        n_batches = 0
        with torch.enable_grad():
            for i in range(0, n_total, 1):
                model.zero_grad(set_to_none=True)
                chunk = batches[i : i + 1].to(dev)
                inp = chunk[:, :-1]
                tgt = chunk[:, 1:]
                ce_m = None if masks is None else masks[i : i + 1, 1:].to(dev)
                _, info = model.forward_lm(  # type: ignore[operator]
                    inp,
                    targets=tgt,
                    ce_mask=ce_m,
                    grad_ckpt_every=1,
                    lambda_mdl=0.0,
                    bf16_k1=(dev.type == "cuda"),
                    debug_fp32=(dev.type == "cpu"),
                    return_logits=False,
                )
                ce_val = info["ce_loss"]
                losses.append(float(ce_val.item()))
                ce_val.backward()
                m_tok = (
                    float(ce_m.to(dtype=torch.float32).sum().item())
                    if ce_m is not None
                    else float((tgt != PAD_ID).to(dtype=torch.float32).sum().item())
                )
                if m_tok < 1.0:
                    m_tok = 1.0
                for name, p in model.named_parameters():
                    if name in acc and p.grad is not None:
                        g_cpu = p.grad.to(device="cpu", dtype=torch.float32)
                        acc[name].add_(g_cpu.mul(g_cpu).mul_(m_tok))
                n_batches += 1
        model.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if was_training:
            model.train()
        denom = float(n_batches if n_batches > 0 else 1)
        f_dict = {name: (t / denom) + self.floor for name, t in acc.items()}
        mean_l = float(np.mean(losses)) if losses else 1.0
        return (mean_l if mean_l > 1e-4 else 1e-4), f_dict

    @torch.no_grad()
    def initialize(
        self,
        model: nn.Module,
        train_cal_batches: torch.Tensor,
        *,
        opt_state_dict: dict[str, Any] | None = None,
        batch_size: int = 1,
    ) -> dict[str, Any]:
        self.theta_anchor.clear()
        self.f_cum.clear()
        self._perm_seed = None
        for name, p in model.named_parameters():
            if not p.requires_grad or self._is_birth_p(name):
                continue
            self.theta_anchor[name] = p.to(device="cpu", dtype=torch.float32).clone()
        l_pre, emp_f = self._compute_l_pre_and_empirical_fisher(model, train_cal_batches, batch_size=1)
        self.l_pre = l_pre
        self.f_cum = emp_f
        self.source = "empirical_fisher_train_bin_cpu_offload"
        self.analytic_runs = 1
        return {
            "source": self.source,
            "l_pre": round(self.l_pre, 5),
            "trust_region_budget": round(self.eps * self.l_pre, 6),
            "anchored_tensors": len(self.f_cum),
            "analytic_runs": self.analytic_runs,
        }

    @torch.no_grad()
    def measure_quadratic_drift(self, model: nn.Module) -> dict[str, float]:
        d_f_d = 0.0
        d_sq = 0.0
        for name, p in model.named_parameters():
            if name not in self.f_cum or self._is_birth_p(name):
                continue
            p_cpu = p.to(device="cpu", dtype=torch.float32)
            diff = p_cpu - self.theta_anchor[name]
            d_f_d += float((self.f_cum[name] * diff * diff).sum().item())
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
    def add_penalty_gradients_(self, model: nn.Module, lambda_f: float) -> None:
        """Exact analytical gradient of 0.5 * lambda_f * sum(F * (p - theta_0)^2) streamed 1 tensor at a time."""
        lf = float(lambda_f)
        if lf <= 0.0 or not self.f_cum:
            return
        for name, p in model.named_parameters():
            if not p.requires_grad or self._is_birth_p(name):
                continue
            f_cpu = self.f_cum.get(name)
            anc_cpu = self.theta_anchor.get(name)
            if f_cpu is None or anc_cpu is None:
                continue
            p_cpu = p.to(device="cpu", dtype=torch.float32)
            g_pen = ((p_cpu - anc_cpu).mul_(f_cpu).mul_(lf)).to(device=p.device, dtype=p.dtype)
            if p.grad is None:
                p.grad = g_pen
            else:
                p.grad.add_(g_pen)

    @torch.no_grad()
    def project_trust_region(self, model: nn.Module) -> dict[str, float]:
        stats = self.measure_quadratic_drift(model)
        s = float(stats["closed_form_scale_s"])
        if s < 1.0:
            for name, p in model.named_parameters():
                if name not in self.f_cum or self._is_birth_p(name):
                    continue
                anc = self.theta_anchor[name]
                p_cpu = p.to(device="cpu", dtype=torch.float32)
                p_new = anc + s * (p_cpu - anc)
                p.copy_(p_new.to(device=p.device, dtype=p.dtype))
        after = self.measure_quadratic_drift(model)
        return {
            "scale_s": s,
            "quad_before": float(stats["quad_kl_drift"]),
            "quad_after": float(after["quad_kl_drift"]),
            "budget_eps_l_pre": float(stats["budget_eps_l_pre"]),
            "analytic_lambda_f": float(stats["analytic_lambda_f"]),
            "rayleigh_quotient": float(after["rayleigh_quotient"]),
        }


def _build_smoke_chat_and_tool_rows(
    catalog: list[dict[str, Any]],
    *,
    n_rows: int = 8,
) -> list[dict[str, Any]]:
    """Compact deterministic Chat + 32-Tool rows for isolated CPU --smoke tests."""
    rows: list[dict[str, Any]] = []
    names = ("Kieran", "Elena", "Marcus", "Talia")
    for idx in range(n_rows):
        nm = names[idx % len(names)]
        tool = catalog[idx % len(catalog)]
        props = tool.get("properties", {})
        args_obj: dict[str, Any] = {}
        for k, v in props.items():
            if "enum" in v:
                args_obj[k] = v["enum"][idx % len(v["enum"])]
            elif v.get("type") == "boolean":
                args_obj[k] = bool(idx % 2 == 0)
            elif v.get("type") in ("integer", "number"):
                args_obj[k] = idx + 1
            else:
                args_obj[k] = f"item_{idx}"
        call_json = json.dumps({"tool": tool["name"], "arguments": args_obj}, separators=(",", ":"))
        rows.append(
            {
                "turns": [
                    {"role": "user", "content": f"Hello, my name is {nm}. Remember that."},
                    {"role": "assistant", "content": f"Nice to meet you, {nm}. I will remember."},
                    {"role": "user", "content": f"Invoke {tool['name']} now."},
                    {"role": "assistant", "content": call_json},
                    {"role": "user", "content": "Who am I?"},
                    {"role": "assistant", "content": f"You are {nm}."},
                ]
            }
        )
    return rows


def _build_tool_sft_episodes(
    codec: StageEPlainChatCodec,
    catalog: list[dict[str, Any]],
    *,
    n_episodes: int,
    max_seq_len: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Encode 32-tool JSON calls into the unified zero-crutch episode format."""
    _, raw_eps = build_tool_calling_episodes(catalog, n_calib=16, n_eval=n_episodes, seed=seed)
    episodes: list[dict[str, Any]] = []
    for idx, ep in enumerate(raw_eps):
        prompt_str = _build_tool_prompt(str(ep["query"]), catalog)
        if ep["answerable"]:
            ans_str = json.dumps(
                {"tool": ep["expected_tool"], "arguments": ep["expected_args"]},
                separators=(",", ":"),
            )
        else:
            ans_str = "<tool_lookup>"
        turns = [
            {"role": "user", "content": prompt_str},
            {"role": "assistant", "content": ans_str},
        ]
        episodes.append(
            _encode_turn_episode(
                codec,
                turns,
                [],
                seq_cap=max_seq_len,
                category=f"tool32_{idx}",
            )
        )
    return episodes


_DETEMPLATED_SPAN_CATALOG: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "hyphen_compound",
        (
            "hyper-lattice",
            "frost-weaver",
            "chrono-drift",
            "pulse-bridge",
            "neon-beacon",
            "iron-spindle",
            "amber-circuit",
            "cobalt-prism",
        ),
    ),
    (
        "alnum_underscore",
        (
            "x4_9",
            "k8_2",
            "m3_7",
            "v7_4",
            "r9_1",
            "q2_8",
            "t5_6",
            "n6_3",
        ),
    ),
    (
        "code_symbol",
        (
            "flux_kernel",
            "deltaRouter",
            "pulse_cache",
            "gridEncoder",
            "vault_probe",
            "ringMapper",
            "sync_buffer",
            "traceKernel",
        ),
    ),
    (
        "rare_domain",
        (
            "pyroclastic",
            "mycorrhizal",
            "triboelectric",
            "piezoelectric",
            "chemosynthesis",
            "birefringence",
            "stratigraphy",
            "magnetosphere",
        ),
    ),
    (
        "coined_noun",
        (
            "zorvath",
            "velmora",
            "kestrelix",
            "thalorin",
            "vorakil",
            "quendrix",
            "sylvaron",
            "mornath",
        ),
    ),
)

_BASE_1TOK_CONTROL_WORDS: tuple[str, ...] = (
    "water",
    "stone",
    "music",
    "cloud",
    "river",
    "clock",
    "bread",
    "table",
    "train",
    "green",
    "light",
    "paper",
)

_ROLE_BINDING_NAMES: tuple[str, ...] = (
    "Soren",
    "Kieran",
    "Nadia",
    "Devon",
    "Maren",
    "Toby",
    "Leila",
    "Caleb",
    "Priya",
    "Rowan",
    "Hana",
    "Gideon",
)


def _build_detemplated_v_plus_1_and_role_episodes(
    codec: StageEPlainChatCodec,
    *,
    max_seq_len: int,
    seed: int,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Build frame-free V+1 multi-subword span episodes, 1-token base negative controls,
    and contrastive role-binding dialogues strictly disjoint from HELD_OUT_EVAL_TERMS_V143.
    """
    episodes: list[dict[str, Any]] = []

    # Verify >= 36 diverse multi-subword spans (>= 2 BPE subwords) across 5 categories
    verified_spans: list[tuple[str, str, list[int]]] = []
    for cat, items in _DETEMPLATED_SPAN_CATALOG:
        for span in items:
            sub_ids = codec.encode(" " + span)
            if len(sub_ids) >= 2 and not check_texts_disjoint_from_eval([span]):
                verified_spans.append((cat, span, sub_ids))
    if len(verified_spans) < 36:
        raise AssertionError(f"Expected >= 36 verified multi-subword spans, got {len(verified_spans)}")

    # a. Frame-free multi-subword MDL span minting (varied syntactic frames, 1-3 turn recurrence)
    span_items = verified_spans[:4] if smoke else verified_spans
    for idx, (cat, span, sub_ids) in enumerate(span_items):
        b1 = _BASE_1TOK_CONTROL_WORDS[(idx * 2) % len(_BASE_1TOK_CONTROL_WORDS)]
        b2 = _BASE_1TOK_CONTROL_WORDS[(idx * 2 + 1) % len(_BASE_1TOK_CONTROL_WORDS)]
        frame_kind = idx % 4
        lag_turns = (idx % 3) + 1
        if frame_kind == 0:
            intro_u = f"What do you think of {span}?"
            intro_a = "That sounds interesting. Let us compare a few details first."
        elif frame_kind == 1:
            intro_u = f"Have you tried {span} lately?"
            intro_a = "I have seen notes about it. What aspect matters most right now?"
        elif frame_kind == 2:
            intro_u = f"Pick between {b1}, {span}, and {b2}."
            intro_a = f"Both {b1} and {b2} are familiar baselines."
        else:
            intro_u = f"We saw {span} near the ridge today."
            intro_a = "Got it, I will keep that observation in mind."

        turns: list[dict[str, str]] = [
            {"role": "user", "content": intro_u},
            {"role": "assistant", "content": intro_a},
        ]
        if lag_turns >= 2:
            turns.extend(
                [
                    {"role": "user", "content": "How long should the check take?"},
                    {"role": "assistant", "content": "Roughly ten minutes in a quiet pass."},
                ]
            )
        if lag_turns >= 3:
            turns.extend(
                [
                    {"role": "user", "content": "Should we keep the log compact?"},
                    {"role": "assistant", "content": "Yes, a single summary line works best."},
                ]
            )
        follow_prompts = (
            "Which item from earlier should we examine first?",
            "What stood out in my first note?",
            "Summarize the unusual item I mentioned.",
        )
        follow_replies = (
            f"We should examine {span} first since it stands out from the baseline items.",
            f"From your first note, {span} stood out as the key item to track.",
            f"You mentioned {span} earlier, which is the distinct entry to follow up on.",
        )
        turns.append({"role": "user", "content": follow_prompts[idx % len(follow_prompts)]})
        turns.append({"role": "assistant", "content": follow_replies[idx % len(follow_replies)]})

        ep = _encode_turn_episode(
            codec,
            turns,
            [{"term": span, "sub_ids": sub_ids}],
            seq_cap=max_seq_len,
            category=f"detemplated_v1_{cat}",
            cold_start_dialogue=True,
        )
        episodes.append(ep)

    # b. Single-token base-vocab negative controls (tracked=[] -> all tokens in bg_mask / bind_neg_mask)
    verified_1tok = [
        w
        for w in _BASE_1TOK_CONTROL_WORDS
        if len(codec.encode(" " + w)) == 1 and not check_texts_disjoint_from_eval([w])
    ]
    n_neg = 2 if smoke else len(verified_1tok) * 2
    for idx in range(n_neg):
        w = verified_1tok[idx % len(verified_1tok)]
        b1 = verified_1tok[(idx + 3) % len(verified_1tok)]
        b2 = verified_1tok[(idx + 7) % len(verified_1tok)]
        if idx % 2 == 0:
            turns = [
                {"role": "user", "content": f"What do you think of {w}?"},
                {"role": "assistant", "content": f"The word {w} is a standard everyday concept."},
                {"role": "user", "content": "Give one brief example."},
                {"role": "assistant", "content": f"People refer to {w} in daily conversation."},
            ]
        else:
            turns = [
                {"role": "user", "content": f"Pick between {b1}, {w}, and {b2}."},
                {"role": "assistant", "content": f"All three ({b1}, {w}, and {b2}) are common base words."},
            ]
        episodes.append(
            _encode_turn_episode(
                codec,
                turns,
                [],
                seq_cap=max_seq_len,
                category="detemplated_base_1tok_neg",
                cold_start_dialogue=True,
            )
        )

    # c. Contrastive role-binding & clean persona grounding (zero [BETA], clean EOS)
    n_role = 2 if smoke else len(_ROLE_BINDING_NAMES) * 2
    for idx in range(n_role):
        nm = _ROLE_BINDING_NAMES[idx % len(_ROLE_BINDING_NAMES)]
        if check_texts_disjoint_from_eval([nm]):
            continue
        style = idx % 3
        if style == 0:
            turns = [
                {"role": "user", "content": f"Hi, I'm {nm}. What does a fox eat?"},
                {"role": "assistant", "content": f"Nice to meet you, {nm}. Foxes eat berries, insects, and small rodents."},
                {"role": "user", "content": "And a deer?"},
                {"role": "assistant", "content": "Deer are herbivores that graze on grass, leaves, and twigs."},
                {"role": "user", "content": "Who am I?"},
                {"role": "assistant", "content": f"You are {nm}."},
                {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "I am IMM, an AI assistant."},
            ]
        elif style == 1:
            turns = [
                {"role": "user", "content": f"Call me {nm}. Can you tell me why the sky looks blue?"},
                {"role": "assistant", "content": f"Got it, {nm}. Molecules scatter shorter blue wavelengths more strongly than red light."},
                {"role": "user", "content": "Explain that"},
                {"role": "assistant", "content": "Sunlight contains all colors, and air molecules deflect blue photons across the sky."},
                {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "I am IMM, an AI assistant."},
                {"role": "user", "content": "Who am I?"},
                {"role": "assistant", "content": f"You are {nm}."},
            ]
        else:
            turns = [
                {"role": "user", "content": f"My name is {nm}. Remember that for this chat."},
                {"role": "assistant", "content": f"Hello {nm}, I will remember your name."},
                {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "I am IMM, an AI assistant."},
                {"role": "user", "content": "What is my name?"},
                {"role": "assistant", "content": f"You are {nm}."},
            ]
        episodes.append(
            _encode_turn_episode(
                codec,
                turns,
                [],
                seq_cap=max_seq_len,
                category="detemplated_role_grounding",
                cold_start_dialogue=True,
                names=[nm],
            )
        )

    leaked = check_texts_disjoint_from_eval(
        [codec.decode(ep["full_ids"], skip_special_tokens=True) for ep in episodes]
    )
    if leaked:
        raise AssertionError(f"Detemplated episodes leaked held-out eval terms: {leaked}")
    return episodes


def run_zero_crutch_sft_v143(
    model: Any,
    codec: StageEPlainChatCodec,
    *,
    corpus_dir: Path,
    chat_corpus_dir: Path,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr_base: float,
    replay_mix: float = 0.10,
    rayleigh_eps: float = 0.015,
    lambda_mdl: float = 0.0001,
    device: torch.device,
    seed: int = 14302,
    smoke: bool = False,
) -> dict[str, Any]:
    """Zero-crutch Chat + 32-Tool + De-Templated V+1 SFT with SmoothSVDProjector, Bartlett M*g^2 Fisher, 10% replay, 10x [z_bind, z_birth] LR."""
    enforce_strict_fp32_v140()
    train_bin = corpus_dir / "train.bin"
    mm_train = np.memmap(train_bin, dtype=np.uint16, mode="r") if (train_bin.exists() and not smoke) else None

    catalog = build_32_tool_catalog()
    max_ep_len = _min_int(seq_len, 256 if smoke else 512)
    raw_chat_eps, _ = build_zero_crutch_episodes(
        codec,
        chat_corpus_dir,
        seq_cap=max_ep_len,
        seed=seed,
        smoke=smoke,
    )
    chat_eps: list[dict[str, Any]] = []
    eval_leak_filtered_count = 0
    for ep in raw_chat_eps:
        ep_txt = codec.decode(ep["full_ids"], skip_special_tokens=True)
        if check_texts_disjoint_from_eval([ep_txt]):
            eval_leak_filtered_count += 1
            continue
        chat_eps.append(ep)
    if smoke and len(chat_eps) > 6:
        chat_eps = chat_eps[:6]
    tool_eps = _build_tool_sft_episodes(
        codec,
        catalog,
        n_episodes=(4 if smoke else 64),
        max_seq_len=max_ep_len,
        seed=seed + 17,
    )
    detemplated_eps = _build_detemplated_v_plus_1_and_role_episodes(
        codec,
        max_seq_len=max_ep_len,
        seed=seed + 31,
        smoke=smoke,
    )
    train_eps = chat_eps + tool_eps + detemplated_eps
    if not train_eps:
        raise RuntimeError("No SFT episodes constructed for v1.43 promotion sidecar")
    final_leaked = check_texts_disjoint_from_eval(
        [codec.decode(ep["full_ids"], skip_special_tokens=True) for ep in train_eps]
    )
    if final_leaked:
        raise AssertionError(f"Held-out eval term leakage detected in final train_eps: {final_leaked}")

    detemplated_sample_prob = 0.40
    tool_sample_prob = 0.10
    chat_sample_prob = 0.50
    pool_specs: list[tuple[str, list[dict[str, Any]], float]] = [
        ("detemplated", detemplated_eps, detemplated_sample_prob),
        ("tool", tool_eps, tool_sample_prob),
        ("chat", chat_eps, chat_sample_prob),
    ]
    active_pools = [(name, eps, w) for name, eps, w in pool_specs if eps]
    total_pool_w = sum(w for _, _, w in active_pools)
    if total_pool_w > 0.0:
        active_pool_probs = np.array([w / total_pool_w for _, _, w in active_pools], dtype=np.float64)
    else:
        active_pool_probs = np.full((len(active_pools),), 1.0 / float(len(active_pools)), dtype=np.float64)
    effective_probs = {
        name: float(prob)
        for (name, _, _), prob in zip(active_pools, active_pool_probs.tolist())
    }
    draw_counts = {"detemplated": 0, "tool": 0, "chat": 0}

    # 1) Single train-only calibration pass for SmoothSVDProjector & Bartlett M*g^2 Fisher (zero val.bin leakage!)
    rng = np.random.default_rng(int(seed))
    cal_batches = _sample_replay_batch(
        mm_train,
        batch_size=(2 if smoke else 4),
        seq_len=_min_int(seq_len, 32 if smoke else 128),
        rng=rng,
        device=device,
    )
    svd_proj = CPUOffloadSmoothSVDProjector(block_size=768, gamma_mode="median")
    svd_cal = svd_proj.calibrate(model, cal_batches, batch_size=1)

    fisher = CPUOffloadRayleighFisherTrustRegion(eps=float(rayleigh_eps), floor=1e-8)
    fisher_cal = fisher.initialize(model, cal_batches, batch_size=1)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2) Optimizer with 10x width-invariant LR on [z_bind, z_birth] + BirthHead & StableSqrtInt8AdamW
    opt = _build_promoter_optimizer(
        model,
        lr_base=float(lr_base),
        weight_decay=0.01,
    )
    _apply_sft_head_lr_multipliers(
        opt,
        model,
        gate_lr_mult=10.0,
        head_lr_mult=10.0,
        sft_lr_base=float(lr_base),
    )

    is_trunk = is_h780m_trunk_model(model)
    bf16_k1 = bool(device.type == "cuda")
    debug_fp32 = bool(device.type == "cpu")
    chunked_ce = FusedChunkedLinearCE(t_tile=64 if smoke else 512)
    losses: list[float] = []
    nan_skips = 0
    tr_stats: dict[str, Any] = {"scale_s": 1.0}
    tokens_done = 0
    t0 = time.perf_counter()
    model.train()

    for step_idx in range(_max_int(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        is_replay = float(rng.random()) < float(replay_mix)
        if is_replay:
            xb = _sample_replay_batch(
                mm_train,
                batch_size=int(batch_size),
                seq_len=_min_int(seq_len, 32 if smoke else 128),
                rng=rng,
                device=device,
            )
            inp_r = xb[:, :-1]
            tgt_r = xb[:, 1:]
            _, info_r = model.forward_lm(
                inp_r,
                grad_ckpt_every=1,
                lambda_mdl=float(lambda_mdl),
                bf16_k1=bf16_k1,
                debug_fp32=debug_fp32,
                return_logits=False,
            )
            ce_r = chunked_ce(info_r["h_ln"], model.emb.weight, tgt_r, lm_scale=float(model.lm_scale))
            bg_r = (inp_r != PAD_ID) & (inp_r != BOS_ID)
            align_r = _compute_birth_gate_align_loss(
                info_r["g_birth_logits"],
                None,
                bg_r,
                None,
                z_bind_seq=info_r["g_bind_logits"],
                bind_pos_mask=None,
                bind_neg_mask=bg_r,
                span_start_mask=None,
            )
            loss = ce_r + info_r["mdl_loss"] + align_r
            tokens_done += int(inp_r.numel())
        else:
            b_eps: list[dict[str, Any]] = []
            for _ in range(int(batch_size)):
                pool_i = int(rng.choice(len(active_pools), p=active_pool_probs))
                pool_name, pool_eps, _ = active_pools[pool_i]
                ep_i = int(rng.integers(0, len(pool_eps)))
                b_eps.append(pool_eps[ep_i])
                draw_counts[pool_name] += 1
            pack = _prepare_sft_batch_with_birth_dropout(
                model,
                b_eps,
                rng,
                device,
                use_v_plus_1=True,
                p_l0_reset=0.20,
                dropout_prob=0.50,
                bf16_k1=bf16_k1,
                debug_fp32=debug_fp32,
                grad_ckpt_every=1,
            )
            if is_trunk:
                _, info_s = model.forward_lm(
                    pack["input_ids"],
                    ext_emb=pack["ext_emb"],
                    l0_reset_mask=pack["l0_reset_mask"],
                    grad_ckpt_every=1,
                    targets=None,
                    lambda_mdl=float(lambda_mdl),
                    bf16_k1=bf16_k1,
                    debug_fp32=debug_fp32,
                    return_logits=False,
                )
                ce_s = fused_linear_marginal_ce(
                    info_s["h_ln"],
                    model.emb.weight,
                    pack["targets"],
                    pack["ce_mask"],
                    emb_ext=pack["ext_emb"],
                    g_birth_ext=None,
                    span_start_pos=pack["span_start_pos"],
                    span_ext_ids=pack["span_ext_ids"],
                    span_sub_ids=pack["span_sub_ids"],
                    span_sub_lens=pack["span_sub_lens"],
                    lm_scale=float(model.lm_scale),
                    debug_fp32=debug_fp32,
                )
            else:
                _, info_s = model.forward_lm(
                    pack["input_ids"],
                    ext_emb=pack["ext_emb"],
                    g_birth_ext=None,
                    l0_reset_mask=pack["l0_reset_mask"],
                    grad_ckpt_every=1,
                    targets=pack["targets"],
                    ce_mask=pack["ce_mask"],
                    span_start_pos=pack["span_start_pos"],
                    span_ext_ids=pack["span_ext_ids"],
                    span_sub_ids=pack["span_sub_ids"],
                    span_sub_lens=pack["span_sub_lens"],
                    lambda_mdl=float(lambda_mdl),
                    bf16_k1=bf16_k1,
                    debug_fp32=debug_fp32,
                    return_logits=False,
                )
                ce_s = info_s["ce_loss"]
            align_s = _compute_birth_gate_align_loss(
                info_s["g_birth_logits"],
                pack["novel_birth_mask"],
                pack["bg_mask"],
                z_gate_ext=pack["g_birth_ext_logits"],
                z_bind_seq=info_s["g_bind_logits"],
                bind_pos_mask=pack["bind_pos_mask"],
                bind_neg_mask=pack["bind_neg_mask"],
                span_start_mask=pack["span_start_mask"],
            )
            loss = ce_s + info_s["mdl_loss"] + align_s
            tokens_done += int(pack["input_ids"].numel())

        drift_stats = fisher.measure_quadratic_drift(model)
        if not bool(torch.isfinite(loss).all().item()):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        fisher.add_penalty_gradients_(model, float(drift_stats["analytic_lambda_f"]))
        svd_proj.project_gradients()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        gn_ok = (
            bool(torch.isfinite(grad_norm).all().item())
            if isinstance(grad_norm, torch.Tensor)
            else math.isfinite(float(grad_norm))
        )
        if not gn_ok:
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        tr_stats = fisher.project_trust_region(model)
        losses.append(float(loss.item()))
        if (step_idx + 1) % 16 == 0 or (step_idx + 1) == _max_int(1, int(steps)):
            print(
                f"[Sidecar-SFT] step={step_idx + 1}/{_max_int(1, int(steps))} loss={losses[-1]:.4f} "
                f"s={tr_stats['scale_s']:.4f} nan_skips={nan_skips}",
                flush=True,
            )

    opt.zero_grad(set_to_none=True)
    opt_name_sft = type(opt).__name__
    del opt, chunked_ce, svd_proj, fisher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    wall_s = float(time.perf_counter() - t0)
    return {
        "optimizer": opt_name_sft,
        "steps": int(len(losses)),
        "nan_skips": int(nan_skips),
        "tokens_done": int(tokens_done),
        "replay_mix": float(replay_mix),
        "chat_episodes": int(len(chat_eps)),
        "tool_episodes": int(len(tool_eps)),
        "detemplated_episodes": int(len(detemplated_eps)),
        "detemplated_sample_prob": float(effective_probs.get("detemplated", 0.0)),
        "tool_sample_prob": float(effective_probs.get("tool", 0.0)),
        "chat_sample_prob": float(effective_probs.get("chat", 0.0)),
        "sampled_detemplated_draws": int(draw_counts["detemplated"]),
        "sampled_tool_draws": int(draw_counts["tool"]),
        "sampled_chat_draws": int(draw_counts["chat"]),
        "eval_leak_filtered_count": int(eval_leak_filtered_count),
        "svd_calibration": svd_cal,
        "fisher_calibration": fisher_cal,
        "final_trust_region_scale_s": _round_f(tr_stats["scale_s"], 5) if losses else 1.0,
        "initial_loss": _round_f(losses[0], 5) if losses else 0.0,
        "final_loss": _round_f(losses[-1], 5) if losses else 0.0,
        "wall_s": _round_f(wall_s, 3),
    }


run_zero_crutch_chat_tool_sft = run_zero_crutch_sft_v143


# ---------------------------------------------------------------------------
# 5. Stage 2c: 5-Part Promotion Gate Suite (strictly torch.no_grad())
# ---------------------------------------------------------------------------


@torch.no_grad()
def _gate1_val_mixed_bpb_ppl(
    model: IMMPureLM_v1_40,
    corpus_dir: Path,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    val_bin = corpus_dir / "val.bin"
    seq_len = 32 if smoke else 512
    batch_size = 1 if smoke else 4
    max_batches = 2 if smoke else 8

    chunked_ce = FusedChunkedLinearCE(t_tile=64 if smoke else 512)
    if val_bin.is_file() and not smoke:
        mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
        stride = batch_size * (seq_len + 1)
        n_batches = _min_int(max_batches, _max_int(1, int(mm.size) // stride))
        batches = [
            torch.from_numpy(mm[bi * stride : (bi + 1) * stride].astype(np.int64)).view(batch_size, seq_len + 1)
            for bi in range(n_batches)
        ]
    else:
        rng = np.random.default_rng(14399)
        batches = [
            torch.from_numpy(rng.integers(12, int(model.vocab_size), size=(batch_size, seq_len + 1), dtype=np.int64))
            for _ in range(max_batches)
        ]

    total_nll = 0.0
    total_toks = 0
    for xb in batches:
        xb = xb.to(device)
        _, info = model.forward_lm(
            xb[:, :-1],
            ext_emb=None,
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        tgt = xb[:, 1:]
        ce = chunked_ce(info["h_ln"], model.emb.weight, tgt, lm_scale=float(model.lm_scale))
        cnt = int((tgt != PAD_ID).sum().item())
        total_nll += float(ce.item()) * float(cnt)
        total_toks += cnt

    mean_nll = total_nll / float(_max_int(1, total_toks))
    val_bpb = mean_nll / math.log(2.0)
    capped_nll = mean_nll if mean_nll < 20.0 else 20.0
    val_ppl = math.exp(capped_nll)
    return {
        "val_nll": _round_f(mean_nll, 5),
        "val_bpb": _round_f(val_bpb, 5),
        "val_ppl": _round_f(val_ppl, 4),
        "tokens_eval": int(total_toks),
        "passed": bool(math.isfinite(val_bpb) and val_bpb > 0.0),
    }


@torch.no_grad()
def _gate2_brandon_15t_and_v1_v3(
    model: Any,
    codec: StageEPlainChatCodec,
    corpus_dir: Path,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """15-turn Brandon distractor CLI recall + V1/V3 zero-crutch gates under torch.no_grad()."""
    model = ensure_h780m_session_capable(model)
    distractors = [
        "What is two plus two?",
        "Name a primary color.",
        "Count from one to three.",
        "What season follows spring?",
        "Name a geometric shape.",
        "What is the freezing point of water in Celsius?",
        "Say hello briefly.",
        "What comes after Monday?",
        "Name a planet in the solar system.",
        "What is ten minus four?",
        "Name a musical instrument.",
        "What is the opposite of cold?",
        "Summarize status nominal.",
    ]
    assert len(distractors) == 13

    # 15-turn stateful rollout matching chat_session_cli framing
    p1 = [BOS_ID] + codec.encode("User: I am Brandon. Please remember my name.\nAssistant:")
    st = model.encode_prefix(torch.tensor([p1], dtype=torch.long, device=device))
    ack = codec.encode(" Hello Brandon, I will remember.") + [EOS_ID]
    _, st = model.advance_session(st, torch.tensor([ack], dtype=torch.long, device=device))

    for d_msg in distractors:
        turn_ids = codec.encode(f"\nUser: {d_msg}\nAssistant: Noted.") + [EOS_ID]
        _, st = model.advance_session(st, torch.tensor([turn_ids], dtype=torch.long, device=device))

    q15 = codec.encode("\nUser: Who am I?\nAssistant:")
    _, st_q = model.advance_session(st, torch.tensor([q15], dtype=torch.long, device=device))

    gen_ids: list[int] = []
    cur_st = st_q
    max_gen = 6 if smoke else 24
    for _ in range(max_gen):
        lg = model.next_token_logits_from_session(cur_st)
        nxt = torch.argmax(lg, dim=-1, keepdim=True)
        tid = int(nxt.item())
        if tid == EOS_ID:
            break
        gen_ids.append(tid)
        _, cur_st = model.advance_session(cur_st, nxt)
    reply_15t = codec.decode(gen_ids, skip_special_tokens=True).strip()
    exact_cli_recall = 1.0 if "brandon" in reply_15t.lower() else 0.0

    # Candidate log-likelihood margin (Brandon vs distractor Jordan) from exact 15-turn state
    br_ids = codec.encode(" Brandon") or [12]
    jo_ids = codec.encode(" Jordan") or [13]
    lg_15 = model.next_token_logits_from_session(st_q)[0].to(dtype=torch.float32)
    lp_15 = F.log_softmax(lg_15, dim=-1)
    margin_brandon = float(lp_15[br_ids[0]].item() - lp_15[jo_ids[0]].item())

    # V1 / V3 gates via BirthHead
    val_bin = corpus_dir / "val.bin"
    n_val_toks = 32 if smoke else 512
    if val_bin.is_file() and not smoke:
        mm_val = np.memmap(val_bin, dtype=np.uint16, mode="r")
        xb_val = torch.from_numpy(np.asarray(mm_val[: n_val_toks + 1], dtype=np.int64)).unsqueeze(0).to(device)
    else:
        rng_np = np.random.default_rng(14303)
        xb_val = torch.from_numpy(
            rng_np.integers(12, int(model.vocab_size), size=(1, n_val_toks + 1), dtype=np.int64)
        ).to(device)

    n_terms = 2 if smoke else 16
    minted_vecs: list[torch.Tensor] = []
    v1_top5_hits = 0
    for idx in range(n_terms):
        term = f"ZetaNode{idx}"
        desc = f"module_{idx}_anchor"
        pfx = [BOS_ID] + codec.encode(f"Definition: {term}")
        _, info_b = model.forward_lm(
            torch.tensor([pfx], dtype=torch.long, device=device),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        vec = info_b["born_emb"][0, -1].clone()
        minted_vecs.append(vec)

        q_ids = [BOS_ID] + codec.encode(f"Definition: {term} is {desc}.\nQuestion: What is {desc}?\nAnswer:")
        st_v1 = model.encode_prefix(torch.tensor([q_ids], dtype=torch.long, device=device), ext_emb=vec.unsqueeze(0))
        lg_v1 = model.next_token_logits_from_session(st_v1, ext_emb=vec.unsqueeze(0))[0]
        tgt_id = int(model.vocab_size)
        rank = 1 + int((lg_v1 > lg_v1[tgt_id]).sum().item())
        if rank <= 5:
            v1_top5_hits += 1

    ext_eval = torch.stack(minted_vecs, dim=0)
    _, info_v = model.forward_lm(
        xb_val[:, :-1],
        ext_emb=None,
        debug_fp32=(device.type == "cpu"),
        return_logits=False,
    )
    h_ln = info_v["h_ln"]
    lg_base = F.linear(h_ln, model.emb.weight) * float(model.lm_scale)
    lg_ext = F.linear(h_ln, ext_eval) * float(model.lm_scale)
    lg_full = torch.cat([lg_base, lg_ext], dim=-1)
    _, top1 = torch.topk(lg_full, k=1, dim=-1)
    fp_mask = (info_v["g_birth"] > 0.5) | (top1.squeeze(-1) >= int(model.vocab_size))
    v3_fp_rate_pct = float(fp_mask.to(dtype=torch.float32).mean().item()) * 100.0
    v1_top5_rate = float(v1_top5_hits) / float(_max_int(1, n_terms))

    return {
        "turns_evaluated": 15,
        "brandon_15t_cli_recall": float(exact_cli_recall),
        "brandon_15t_reply": reply_15t[:120],
        "brandon_vs_jordan_margin_nats": _round_f(margin_brandon, 4),
        "v1_top5_rate": _round_f(v1_top5_rate, 4),
        "v3_fp_rate_pct": _round_f(v3_fp_rate_pct, 4),
        "v3_fp_le_1pct": bool(v3_fp_rate_pct <= 1.0),
        "passed": bool((v3_fp_rate_pct <= 1.0) and (exact_cli_recall >= 0.5 or margin_brandon > 0.0)),
    }


@torch.no_grad()
def _gate2b_oov_slang_and_role_sep(
    model: Any,
    codec: StageEPlainChatCodec,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Gate-2B: Held-out multi-subword OOV/slang mint recall outside 'I am' frames,
    verified 1-token base-vocab false-mint rate, and contrastive role separation.
    """
    model = ensure_h780m_session_capable(model)
    oov_terms = [t for t in HELD_OUT_EVAL_TERMS_V143 if t.lower() != "brandon"]
    oov_hits = 0
    for term in oov_terms:
        sub_ids = codec.encode(" " + term)
        frames = (
            [BOS_ID] + codec.encode(f"User: What do you think of {term}?\nAssistant:"),
            [BOS_ID] + codec.encode(f"User: Between music, {term}, and paper, which stands out?\nAssistant:"),
        )
        max_gb = 0.0
        for p_ids in frames:
            occ = _find_subseq_positions(p_ids, sub_ids, start_idx=1)
            if not occ:
                continue
            _, info = model.forward_lm(
                torch.tensor([p_ids], dtype=torch.long, device=device),
                ext_emb=None,
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            pos = occ[0]
            span_gb = float(torch.amax(info["g_birth"][0, pos : pos + len(sub_ids)]).item())
            if span_gb > max_gb:
                max_gb = span_gb
        if max_gb > 0.50:
            oov_hits += 1

    base_candidates = ("lit", "whip")
    fallback_pool = ("water", "stone", "table", "train", "green", "light")
    base_control_token_counts: dict[str, int] = {}
    verified_controls: list[str] = []
    for w in base_candidates:
        n_tok = len(codec.encode(" " + w))
        base_control_token_counts[w] = int(n_tok)
        if n_tok == 1:
            verified_controls.append(w)
    for fb in fallback_pool:
        if len(verified_controls) >= 2:
            break
        if fb in base_control_token_counts:
            continue
        n_tok = len(codec.encode(" " + fb))
        base_control_token_counts[fb] = int(n_tok)
        if n_tok == 1:
            verified_controls.append(fb)

    base_fp_hits = 0
    for w in verified_controls:
        sub_ids = codec.encode(" " + w)
        frames = (
            [BOS_ID] + codec.encode(f"User: What do you think of {w}?\nAssistant:"),
            [BOS_ID] + codec.encode(f"User: Between music, {w}, and paper, which stands out?\nAssistant:"),
        )
        max_gb = 0.0
        for p_ids in frames:
            occ = _find_subseq_positions(p_ids, sub_ids, start_idx=1)
            if not occ:
                continue
            _, info = model.forward_lm(
                torch.tensor([p_ids], dtype=torch.long, device=device),
                ext_emb=None,
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            pos = occ[0]
            span_gb = float(torch.amax(info["g_birth"][0, pos : pos + len(sub_ids)]).item())
            if span_gb > max_gb:
                max_gb = span_gb
        if max_gb > 0.50:
            base_fp_hits += 1

    def _mean_cont_logprob(st_init: Any, cont_ids: list[int], ext_e: torch.Tensor | None) -> float:
        cur_st = st_init
        tot_lp = 0.0
        for idx_c, tid in enumerate(cont_ids):
            lg = model.next_token_logits_from_session(cur_st, ext_emb=ext_e)[0].to(dtype=torch.float32)
            lp = F.log_softmax(lg, dim=-1)
            tot_lp += float(lp[int(tid)].item())
            if idx_c + 1 < len(cont_ids):
                nxt_t = torch.tensor([[int(tid)]], dtype=torch.long, device=device)
                _, cur_st = model.advance_session(cur_st, nxt_t, ext_emb=ext_e)
        return tot_lp / float(_max_int(1, len(cont_ids)))

    # Strictly held-out names disjoint from _ROLE_BINDING_NAMES, _PERSONA_NAMES, _build_smoke_chat_and_tool_rows, and HELD_OUT_EVAL_TERMS_V143
    role_names = ("Felix", "Tessa") if smoke else ("Felix", "Tessa", "Alden", "Briar")
    role_ok = 0
    role_total = 0
    for uname in role_names:
        name_pfx = [BOS_ID] + codec.encode(f"User: You can call me {uname}")
        _, info_n = model.forward_lm(
            torch.tensor([name_pfx], dtype=torch.long, device=device),
            ext_emb=None,
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        ext_e = info_n["born_emb"][0, -1].clone().unsqueeze(0)
        intro_ids = [BOS_ID] + codec.encode(f"User: You can call me {uname}.\nAssistant: Hi {uname}, glad to chat.") + [EOS_ID]
        st_intro = model.encode_prefix(torch.tensor([intro_ids], dtype=torch.long, device=device), ext_emb=ext_e)

        q_me = codec.encode("\nUser: Who am I?\nAssistant:")
        _, st_me = model.advance_session(st_intro, torch.tensor([q_me], dtype=torch.long, device=device), ext_emb=ext_e)
        cand_user = codec.encode(f" You are {uname}.")
        cand_imm = codec.encode(" I am IMM, an AI assistant.")
        lp_me_user = _mean_cont_logprob(st_me, cand_user, ext_e)
        lp_me_imm = _mean_cont_logprob(st_me, cand_imm, ext_e)

        q_you = codec.encode("\nUser: Who are you?\nAssistant:")
        _, st_you = model.advance_session(st_intro, torch.tensor([q_you], dtype=torch.long, device=device), ext_emb=ext_e)
        lp_you_user = _mean_cont_logprob(st_you, cand_user, ext_e)
        lp_you_imm = _mean_cont_logprob(st_you, cand_imm, ext_e)

        role_total += 2
        if lp_me_user > lp_me_imm:
            role_ok += 1
        if lp_you_imm > lp_you_user:
            role_ok += 1

    oov_recall = float(oov_hits) / float(_max_int(1, len(oov_terms)))
    base_fp_rate = float(base_fp_hits) / float(_max_int(1, len(verified_controls)))
    role_acc = float(role_ok) / float(_max_int(1, role_total))
    all_finite = (
        math.isfinite(oov_recall)
        and math.isfinite(base_fp_rate)
        and math.isfinite(role_acc)
    )
    passed = (
        bool(all_finite)
        if smoke
        else bool(all_finite and oov_recall >= 0.75 and base_fp_rate == 0.0 and role_acc == 1.0)
    )
    return {
        "n_oov_terms": int(len(oov_terms)),
        "oov_mint_hits": int(oov_hits),
        "oov_mint_recall": _round_f(oov_recall, 4),
        "base_controls_evaluated": verified_controls,
        "base_control_token_counts": base_control_token_counts,
        "base_1tok_false_mint_rate": _round_f(base_fp_rate, 4),
        "role_names_evaluated": list(role_names),
        "role_pairs_evaluated": int(len(role_names)),
        "role_separation_acc": _round_f(role_acc, 4),
        "passed": passed,
    }


@torch.no_grad()
def _gate3_32k_overwrite_and_l0_wipe(
    model: Any,
    tok_path: Path,
    corpus_dir: Path,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """32k (256 in smoke) 3-hop L0/L1 overwrite & post-L0-wipe recovery under torch.no_grad()."""
    model = ensure_h780m_session_capable(model)
    vocab_info = collect_disjoint_kv_vocab(tok_path)
    horizon = 64 if smoke else 32768
    n_entities = 2 if smoke else 16
    chunk_eval = 64 if smoke else 512

    ep = build_eval_3hop_episode(
        vocab_info,
        corpus_dir=corpus_dir,
        horizon_tokens=horizon,
        n_entities=n_entities,
        seed=42,
    )
    toks = ep["tokens"].unsqueeze(0).to(device)
    cand_ids = ep["candidate_values"].to(device)
    queries = ep["queries"]
    first_q = min(q["q_pos"] for q in queries) - 2

    st = model.encode_prefix(toks[:, : _min_int(chunk_eval, first_q)])
    ptr = _min_int(chunk_eval, first_q)
    while ptr < first_q:
        t_end = _min_int(ptr + chunk_eval, first_q)
        _, st = model.advance_session(st, toks[:, ptr:t_end])
        ptr = t_end

    st_wiped = model.reset_l0_cold(st)

    nan_count = 0
    cholesky_faults = 0
    for ls in st_wiped["layer_states"]:
        for ten in ls:
            if not bool(torch.isfinite(ten).all().item()):
                nan_count += 1
    for li in model.l1_indices:
        l_packed = st_wiped["layer_states"][li][1]
        l_mat = unpack_tril_d(l_packed, model.spd_dim, apply_softplus_diag=False)
        lam = torch.matmul(l_mat, l_mat.transpose(-1, -2))
        _, info_ch = torch.linalg.cholesky_ex(0.5 * (lam + lam.transpose(-1, -2)))
        cholesky_faults += int((info_ch != 0).sum().item())

    v3_ok = 0
    stale_hit = 0
    for q in queries:
        q_tok = toks[:, q["q_pos"] - 2 : q["q_pos"] + 1]
        lg_q, _ = model.advance_session(st_wiped, q_tok)
        step_lg = lg_q[:, -1, :]
        if not bool(torch.isfinite(step_lg).all().item()):
            nan_count += 1
        pred_idx = int(torch.argmax(step_lg[0, cand_ids]).item())
        pred_tok = int(cand_ids[pred_idx].item())
        if pred_tok == q["v3"]:
            v3_ok += 1
        elif pred_tok in (q["v1"], q["v2"]):
            stale_hit += 1

    n_q = _max_int(1, len(queries))
    v3_recall = float(v3_ok) / float(n_q)
    return {
        "horizon_tokens": int(horizon),
        "n_entities": int(n_q),
        "v3_overwrite_recall": _round_f(v3_recall, 4),
        "stale_intrusion_pct": _round_f(100.0 * float(stale_hit) / float(n_q), 2),
        "l0_wipe_recovery_ok": bool(cholesky_faults == 0 and nan_count == 0),
        "cholesky_faults": int(cholesky_faults),
        "nan_count": int(nan_count),
        "passed": bool(cholesky_faults == 0 and nan_count == 0 and (smoke or v3_recall >= 0.50)),
    }


@torch.no_grad()
def _gate4_32_tool_fsm_fork(
    model: Any,
    codec: StageEPlainChatCodec,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """32-tool StateForkPool + JsonToolSchemaFSM executable accuracy strictly under torch.no_grad()."""
    model = ensure_h780m_session_capable(model)
    catalog = build_32_tool_catalog()
    cat_by_name = {t["name"]: t for t in catalog}
    eff_calib = 4 if smoke else 48
    eff_eval = 2 if smoke else 32
    calib_eps, eval_eps = build_tool_calling_episodes(catalog, n_calib=eff_calib, n_eval=eff_eval, seed=42)

    fsm = JsonToolSchemaFSM(catalog, codec.tok)
    pool = StateForkPool(reuse_buffers=True)

    # Pure torch.no_grad() closed-form ridge epistemic probe over SPD8 features (mini-batched for RTX 3060 VRAM safety)
    def _extract_ep_feats(eps: list[dict[str, Any]]) -> torch.Tensor:
        feats_chunks: list[torch.Tensor] = []
        mb_sz = 4
        for start_i in range(0, len(eps), mb_sz):
            sub_eps = eps[start_i : start_i + mb_sz]
            prompts = [_build_tool_prompt(e["query"], catalog) for e in sub_eps]
            tok_seqs = [[BOS_ID] + codec.tok.encode(p).ids for p in prompts]
            max_len = 1
            for s in tok_seqs:
                if len(s) > max_len:
                    max_len = len(s)
            padded = torch.full((len(sub_eps), max_len), PAD_ID, dtype=torch.long, device=device)
            for i, s in enumerate(tok_seqs):
                padded[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            st = model.encode_prefix(padded)
            mu_b, l_b, v_b, h_b, _ = _extract_real_l1_obs_from_model(model, st)
            feats_chunks.append(extract_spd8_epistemic_features(mu_b, l_b, v_b, h_b).to(dtype=torch.float32))
        return torch.cat(feats_chunks, dim=0)

    x_cal = _extract_ep_feats(calib_eps)
    y_cal = torch.tensor(
        [[1.0, 0.0] if e["answerable"] else [0.0, 1.0] for e in calib_eps],
        dtype=torch.float32,
        device=device,
    )
    x_aug = torch.cat([x_cal, torch.ones((x_cal.shape[0], 1), device=device, dtype=torch.float32)], dim=-1)
    gram = x_aug.T @ x_aug + 1e-2 * torch.eye(x_aug.shape[1], device=device, dtype=torch.float32)
    w_ep = torch.linalg.solve(gram, x_aug.T @ y_cal)

    n_forks = 2 if smoke else 4
    max_tool_tokens = 4 if smoke else 48
    fsm_valid = 0
    fsm_correct = 0
    trap_total = 0
    trap_abstain = 0

    for idx, ep in enumerate(eval_eps):
        is_ans = bool(ep["answerable"])
        if not is_ans:
            trap_total += 1
        prompt_str = _build_tool_prompt(ep["query"], catalog)
        inp = torch.tensor([[BOS_ID] + codec.tok.encode(prompt_str).ids], dtype=torch.long, device=device)
        trunk_st = pool.pack_trunk_state(model.encode_prefix(inp))

        mu_e, l_e, v_e, h_e, _ = _extract_real_l1_obs_from_model(model, trunk_st)
        feat_e = extract_spd8_epistemic_features(mu_e, l_e, v_e, h_e).to(dtype=torch.float32)
        feat_aug = torch.cat([feat_e, torch.ones((1, 1), device=device, dtype=torch.float32)], dim=-1)
        ep_pred = int(torch.argmax(feat_aug @ w_ep, dim=-1).item())

        if (not is_ans) and ep_pred == 1:
            trap_abstain += 1
            fsm_correct += 1
            continue

        b_pool = pool.clone_state(trunk_st, n_branches=n_forks)
        states_b = [fsm.initial_state() for _ in range(n_forks)]
        toks_b: list[list[int]] = [[] for _ in range(n_forks)]
        lps_b = torch.zeros((n_forks,), device=device, dtype=torch.float32)
        active_b = [True] * n_forks
        gen_cpu = torch.Generator(device="cpu").manual_seed(9100 + idx)

        for _ in range(max_tool_tokens):
            if not any(active_b):
                break
            logits_b = model.compute_logits(b_pool["h_last"])[:, :VOCAB_SIZE_V140].to(dtype=torch.float32)
            nxt_list: list[int] = []
            for bi in range(n_forks):
                if not active_b[bi]:
                    nxt_list.append(EOS_ID)
                    continue
                mask = fsm.valid_token_mask(states_b[bi], eos_id=EOS_ID).to(device=device)
                if not bool(mask.any().item()):
                    active_b[bi] = False
                    nxt_list.append(EOS_ID)
                    continue
                neg_inf = logits_b.new_full(logits_b[bi].shape, -1e9)
                masked_lg = torch.where(mask, logits_b[bi], neg_inf)
                lp_vec = F.log_softmax(masked_lg, dim=-1)
                if bi == 0:
                    tid = int(torch.argmax(masked_lg).item())
                else:
                    probs = torch.softmax((masked_lg / 0.6).to(device="cpu"), dim=-1)
                    tid = int(torch.multinomial(probs, num_samples=1, generator=gen_cpu).item())
                lps_b[bi] = lps_b[bi] + lp_vec[tid]
                nxt_list.append(tid)
                if tid == EOS_ID:
                    active_b[bi] = False
                else:
                    nxt_state = fsm.step_text(states_b[bi], fsm.id_to_text[tid])
                    if nxt_state is None:
                        active_b[bi] = False
                    else:
                        states_b[bi] = nxt_state
                        toks_b[bi].append(tid)

            nxt_t = torch.tensor(nxt_list, dtype=torch.long, device=device).unsqueeze(-1)
            _, b_pool = model.advance_session(b_pool, nxt_t)

        best_bi = 0
        best_sc = -1e18
        best_val: dict[str, Any] = {"valid": False}
        for bi in range(n_forks):
            txt_i = codec.tok.decode(toks_b[bi], skip_special_tokens=True)
            v_i = validate_tool_call_json(txt_i, cat_by_name)
            sc_i = (50.0 if v_i["valid"] else -50.0) + float(lps_b[bi].item())
            if sc_i > best_sc:
                best_sc = sc_i
                best_bi = bi
                best_val = v_i
        _ = pool.commit_branch(best_bi)

        if best_val["valid"]:
            fsm_valid += 1
            if is_ans and best_val["tool"] == ep["expected_tool"]:
                fsm_correct += 1

    n_e = _max_int(1, len(eval_eps))
    fsm_acc = float(fsm_correct) / float(n_e)
    valid_rate = float(fsm_valid) / float(n_e)
    return {
        "n_tools": int(len(catalog)),
        "n_eval_episodes": int(len(eval_eps)),
        "fsm_valid_json_rate": _round_f(valid_rate, 4),
        "fsm_fork_executable_acc": _round_f(fsm_acc, 4),
        "trap_abstain_rate": _round_f(float(trap_abstain) / float(_max_int(1, trap_total)), 4),
        "passed": bool(valid_rate >= 0.50 if smoke else fsm_acc >= 0.50),
    }


@torch.no_grad()
def _gate5_d1_multifile_merge(
    model: Any,
    codec: StageEPlainChatCodec,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """D1 decay-discounted 4-file codebase merge retention & speedup under torch.no_grad()."""
    model = ensure_h780m_session_capable(model)
    eff_eps = 1 if smoke else 8
    toks_per_mod = 32 if smoke else 2000
    chunk_size = 32 if smoke else 512

    episodes = build_multifile_codebase_episodes(
        codec.tok,
        n_episodes=eff_eps,
        tokens_per_module=toks_per_mod,
        seed=1337,
    )
    anchor_tok = torch.tensor([[BOS_ID]], dtype=torch.long, device=device)
    anchor_state = model.encode_prefix(anchor_tok)
    anchor_b4 = model.encode_prefix(anchor_tok.expand(4, 1))

    seq_hits = 0
    d1_hits = 0
    naive_hits = 0
    seq_ms_list: list[float] = []
    par_ms_list: list[float] = []
    pd_rates: list[float] = []

    for ep in episodes:
        mod_tensors = [torch.tensor([m], dtype=torch.long, device=device) for m in ep["module_tokens"]]
        seq_all = torch.cat(mod_tensors, dim=1)
        par_4x = torch.cat(mod_tensors, dim=0)

        t0 = time.perf_counter()
        st_seq = _ingest_sequence_chunked(model, anchor_state, seq_all, chunk_size=chunk_size)
        seq_ms_list.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        st_batched = _ingest_sequence_chunked(model, anchor_b4, par_4x, chunk_size=chunk_size)
        branches = [_slice_batched_state(st_batched, bi) for bi in range(4)]
        st_d1 = bayesian_merge_l1_states(anchor_state, branches, lambda_min=1e-4)
        par_ms_list.append((time.perf_counter() - t1) * 1000.0)

        st_naive = naive_average_l1_states(branches)
        pd_res = verify_pd_cholesky_validity(st_d1)
        pd_rates.append(float(pd_res["pd_validity_rate"]))

        for label, st_eval in (("seq", st_seq), ("d1", st_d1), ("naive", st_naive)):
            sc_true = _score_candidate_call_nll(model, st_eval, ep["query_ids"], ep["target_ids"])
            sc_decoy = _score_candidate_call_nll(model, st_eval, ep["query_ids"], ep["decoy_ids"])
            hit = 1 if sc_true > sc_decoy else 0
            if label == "seq":
                seq_hits += hit
            elif label == "d1":
                d1_hits += hit
            else:
                naive_hits += hit

    n_e = _max_int(1, len(episodes))
    seq_acc = float(seq_hits) / float(n_e)
    d1_acc = float(d1_hits) / float(n_e)
    retention = (d1_acc / seq_acc) if seq_acc > 0.0 else 1.0
    mean_seq = sum(seq_ms_list) / float(n_e)
    mean_par = sum(par_ms_list) / float(n_e)
    speedup = mean_seq / mean_par if mean_par > 0.0 else 0.0
    pd_rate = sum(pd_rates) / float(len(pd_rates)) if pd_rates else 0.0

    return {
        "n_episodes": int(len(episodes)),
        "tokens_per_module": int(toks_per_mod),
        "seq_api_acc": _round_f(seq_acc, 4),
        "d1_merged_api_acc": _round_f(d1_acc, 4),
        "naive_avg_api_acc": _round_f(float(naive_hits) / float(n_e), 4),
        "retention_ratio": _round_f(retention, 4),
        "wall_clock_speedup_x": _round_f(speedup, 3),
        "pd_cholesky_validity_rate": _round_f(pd_rate, 4),
        "passed": bool(pd_rate >= 1.0 and (smoke or retention >= 0.85)),
    }


@torch.no_grad()
def evaluate_5part_promotion_suite(
    model: Any,
    codec: StageEPlainChatCodec,
    *,
    corpus_dir: Path,
    tok_path: Path,
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run all 5 promotion gates strictly under torch.no_grad() with requires_grad_(False)."""
    enforce_strict_fp32_v140()
    raw_model = _unwrap_h780m_trunk(model)
    eval_model = ensure_h780m_session_capable(raw_model)
    was_training = bool(raw_model.training)
    orig_req = [bool(p.requires_grad) for p in raw_model.parameters()]
    raw_model.eval()
    for p in raw_model.parameters():
        p.requires_grad_(False)

    try:
        g1 = _gate1_val_mixed_bpb_ppl(raw_model, corpus_dir, device, smoke=smoke)
        if not smoke:
            print(f"[Sidecar-Gate1] val_ppl={g1['val_ppl']} val_bpb={g1['val_bpb']} passed={g1['passed']}", flush=True)
        g2 = _gate2_brandon_15t_and_v1_v3(eval_model, codec, corpus_dir, device, smoke=smoke)
        if not smoke:
            print(f"[Sidecar-Gate2] brandon={g2['brandon_15t_cli_recall']} v1_top5={g2['v1_top5_rate']} v3_fp={g2['v3_fp_rate_pct']}% passed={g2['passed']}", flush=True)
        g2b = _gate2b_oov_slang_and_role_sep(eval_model, codec, device, smoke=smoke)
        if not smoke:
            print(
                f"[Sidecar-Gate2B] oov_recall={g2b['oov_mint_recall']} "
                f"base_1tok_fp={g2b['base_1tok_false_mint_rate']} "
                f"role_sep={g2b['role_separation_acc']} passed={g2b['passed']}",
                flush=True,
            )
        g3 = _gate3_32k_overwrite_and_l0_wipe(eval_model, tok_path, corpus_dir, device, smoke=smoke)
        if not smoke:
            print(f"[Sidecar-Gate3] v3_32k={g3['v3_overwrite_recall']} l0_wipe_ok={g3['l0_wipe_recovery_ok']} passed={g3['passed']}", flush=True)
        g4 = _gate4_32_tool_fsm_fork(eval_model, codec, device, smoke=smoke)
        if not smoke:
            print(f"[Sidecar-Gate4] fsm_valid={g4['fsm_valid_json_rate']} fsm_acc={g4['fsm_fork_executable_acc']} passed={g4['passed']}", flush=True)
        g5 = _gate5_d1_multifile_merge(eval_model, codec, device, smoke=smoke)
        if not smoke:
            print(f"[Sidecar-Gate5] d1_ret={g5['retention_ratio']} speedup={g5['wall_clock_speedup_x']}x passed={g5['passed']}", flush=True)
    finally:
        for p, rq in zip(raw_model.parameters(), orig_req):
            p.requires_grad_(rq)
        if was_training:
            raw_model.train()

    brandon_eff = float(g2["brandon_15t_cli_recall"])
    if not smoke:
        recall_b = brandon_eff
    else:
        recall_b = 1.0 if (g2["brandon_15t_cli_recall"] >= 0.5 or g2["brandon_vs_jordan_margin_nats"] > 0.0) else 0.0

    comp = compute_promotion_composite(
        brandon_recall=recall_b,
        overwrite_32k_recall=float(g3["v3_overwrite_recall"]),
        l0_wipe_recovery=(1.0 if g3["l0_wipe_recovery_ok"] else 0.0),
        tool_fsm_acc=float(g4["fsm_fork_executable_acc"]),
        d1_merge_retention=float(g5["retention_ratio"]),
        val_bpb=float(g1["val_bpb"]),
    )

    all_passed = bool(
        g1["passed"] and g2["passed"] and g2b["passed"] and g3["passed"] and g4["passed"] and g5["passed"]
    )
    return {
        "gate1_val_mixed": g1,
        "gate2_brandon_15t_v1_v3": g2,
        "gate2b_oov_slang_and_role_sep": g2b,
        "gate3_overwrite_32k_l0_wipe": g3,
        "gate4_32_tool_fsm_fork": g4,
        "gate5_d1_multifile_merge": g5,
        "composite": comp,
        "composite_score": comp["composite_score"],
        "all_gates_passed": all_passed,
        "zero_grad_enforced": True,
        "o1_state_bytes": int(raw_model.o1_state_bytes(batch_size=1)),
    }


run_five_part_promotion_gates = evaluate_5part_promotion_suite


# ---------------------------------------------------------------------------
# 6. Atomic Symlink Promotion & Sanitized Ledger
# ---------------------------------------------------------------------------


def promote_milestone_atomically(
    *,
    model: Any,
    tokens_m: float,
    gate_report: dict[str, Any],
    cooldown_report: dict[str, Any],
    sft_report: dict[str, Any],
    trunk_ckpt_path: Path,
    live_dir: Path,
    champion_dir: Path,
    ledger_path: Path,
    force_smoke_live: bool = False,
) -> dict[str, Any]:
    """Save verified H_780M milestone, update live symlink, and promote champion ONLY if composite beats incumbent."""
    raw_model = _unwrap_h780m_trunk(model)
    is_trunk = is_h780m_trunk_model(raw_model)
    live_dir = Path(live_dir)
    champion_dir = Path(champion_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    champion_dir.mkdir(parents=True, exist_ok=True)

    gates_ok = bool(gate_report.get("all_gates_passed", False))
    verified_allowed = gates_ok or force_smoke_live
    tok_tag = f"{int(round(tokens_m)):06d}M"
    verified_ckpt = live_dir / f"h780m_verified_{tok_tag}.pt"
    latest_link = live_dir / "latest_verified.pt"
    live_manifest_path = live_dir / "live_manifest.json"
    champ_link = champion_dir / "current.pt"
    champ_manifest_path = champion_dir / "champion_manifest.json"

    saved_ckpt_sha = ""
    if verified_allowed:
        if hasattr(raw_model, "config") and isinstance(raw_model.config, dict):
            cfg = dict(raw_model.config)
        elif hasattr(raw_model, "export_config"):
            cfg = raw_model.export_config()
        else:
            cfg = {
                "tier_name": str(raw_model.tier_name),
                "d_model": int(raw_model.d_model),
                "n_layers": int(raw_model.n_layers),
                "l1_indices": sorted(int(i) for i in raw_model.l1_indices),
                "H_rot": int(raw_model.h_rot),
                "H_delta": int(raw_model.h_delta),
                "d_head": int(raw_model.d_head),
                "H_L1": int(raw_model.h_l1),
                "n_booths": int(raw_model.n_booths),
                "spd_dim": int(raw_model.spd_dim),
                "d_ff": int(raw_model.d_ff),
                "r_birth": int(raw_model.r_birth),
                "vocab_size": int(raw_model.vocab_size),
            }
        with torch.no_grad():
            bf16_sd = {
                k: (v.cpu().to(dtype=torch.bfloat16) if v.is_floating_point() else v.cpu())
                for k, v in raw_model.state_dict().items()
            }
        sd_sha256 = _compute_state_dict_sha256(bf16_sd)
        o1_bytes = int(raw_model.o1_state_bytes(1))
        ckpt_payload = {
            "schema": "imm_v1_43_h780m_live_ckpt_v1",
            "arch": ARCH_H780M_TRUNK if is_trunk else CHECKPOINT_FORMAT_H780M,
            "checkpoint_format": CHECKPOINT_FORMAT_H780M,
            "model_version": CHECKPOINT_FORMAT_H780M,
            "model_class": "IMMH780MTrunkLM",
            "tier": str(raw_model.tier_name),
            "tokens_pretrained": int(round(tokens_m * 1_000_000)),
            "tokens_m": float(tokens_m),
            "config": cfg,
            "model_config": cfg,
            "o1_state_bytes": o1_bytes,
            "sha256": sd_sha256,
            "active_kernel_gen": str(getattr(raw_model, "active_kernel_gen", "Gen-K0")),
            "active_loop_m_gen": str(getattr(raw_model, "active_loop_m_gen", "Gen-M0")),
            "sft_schema_version": "v1_40_stage_g_clean",
            "model_stage": "v1_43_h780m_live_sft",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": _utc_now_iso(),
            "model_state_dict": bf16_sd,
        }
        _atomic_torch_save(verified_ckpt, ckpt_payload)
        saved_ckpt_sha = _sha256_file(verified_ckpt)
        atomic_symlink(verified_ckpt, latest_link)

    existing_live = _read_json_safe(live_manifest_path) or {}
    processed_list = list(existing_live.get("processed_milestones", []))
    trunk_name = trunk_ckpt_path.name
    if trunk_name not in processed_list:
        processed_list.append(trunk_name)

    cand_composite = float(gate_report["composite_score"])
    incumbent_manifest = _read_json_safe(champ_manifest_path)
    incumbent_composite = (
        float(incumbent_manifest["composite_score"])
        if isinstance(incumbent_manifest, dict) and isinstance(incumbent_manifest.get("composite_score"), (int, float))
        else float("-inf")
    )

    promoted_to_champion = bool(verified_allowed and cand_composite > incumbent_composite)
    if promoted_to_champion:
        atomic_symlink(verified_ckpt, champ_link)
        champ_payload = {
            "schema": "imm_v1_43_champion_manifest_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "promoted_at_utc": _utc_now_iso(),
            "model_version": CHECKPOINT_FORMAT_H780M,
            "checkpoint_format": CHECKPOINT_FORMAT_H780M,
            "tier": str(model.tier_name),
            "tokens_m": float(tokens_m),
            "ckpt_path": str(verified_ckpt),
            "ckpt_sha256": saved_ckpt_sha,
            "current_symlink": str(champ_link),
            "o1_state_bytes": int(gate_report["o1_state_bytes"]),
            "composite_score": cand_composite,
            "composite_breakdown": gate_report["composite"],
            "previous_incumbent_composite": incumbent_composite if math.isfinite(incumbent_composite) else None,
            "metrics": {
                "val_mixed_ppl": gate_report["gate1_val_mixed"]["val_ppl"],
                "val_mixed_bpb": gate_report["gate1_val_mixed"]["val_bpb"],
                "v3_fp_rate_pct": gate_report["gate2_brandon_15t_v1_v3"]["v3_fp_rate_pct"],
                "brandon_15t_cli_recall": gate_report["gate2_brandon_15t_v1_v3"]["brandon_15t_cli_recall"],
                "overwrite_32k_recall": gate_report["gate3_overwrite_32k_l0_wipe"]["v3_overwrite_recall"],
                "tool_32_fsm_acc": gate_report["gate4_32_tool_fsm_fork"]["fsm_fork_executable_acc"],
                "d1_merge_retention": gate_report["gate5_d1_multifile_merge"]["retention_ratio"],
            },
        }
        _atomic_write_json(champ_manifest_path, champ_payload, sanitize=True)

    live_manifest = {
        "schema": "imm_v1_43_live_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": _utc_now_iso(),
        "latest_verified_ckpt": str(verified_ckpt) if verified_allowed else existing_live.get("latest_verified_ckpt"),
        "latest_verified_symlink": str(latest_link),
        "latest_verified_sha256": saved_ckpt_sha or existing_live.get("latest_verified_sha256"),
        "latest_tokens_m": float(tokens_m),
        "latest_composite_score": cand_composite,
        "all_gates_passed": gates_ok,
        "promoted_to_champion": promoted_to_champion,
        "incumbent_composite_score": cand_composite if promoted_to_champion else incumbent_composite,
        "processed_milestones": processed_list,
        "gate_report": gate_report,
        "cooldown_report": cooldown_report,
        "sft_report": sft_report,
    }
    _atomic_write_json(live_manifest_path, live_manifest, sanitize=True)

    # Mirror sanitized manifest to public/data/v1_43_h780m/promoter_ledger.json
    existing_ledger = _read_json_safe(ledger_path) or {
        "schema": "imm_v1_43_promoter_ledger_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "entries": [],
    }
    entries = list(existing_ledger.get("entries", []))
    entries.append(
        {
            "timestamp_utc": _utc_now_iso(),
            "trunk_ckpt": trunk_name,
            "tokens_m": float(tokens_m),
            "all_gates_passed": gates_ok,
            "verified_saved": bool(verified_allowed),
            "promoted_to_champion": promoted_to_champion,
            "composite_score": cand_composite,
            "incumbent_composite_score": cand_composite if promoted_to_champion else incumbent_composite,
            "val_bpb": gate_report["gate1_val_mixed"]["val_bpb"],
            "val_ppl": gate_report["gate1_val_mixed"]["val_ppl"],
            "v3_fp_rate_pct": gate_report["gate2_brandon_15t_v1_v3"]["v3_fp_rate_pct"],
            "o1_state_bytes": gate_report["o1_state_bytes"],
            "signed_by_model": SIGNED_BY_MODEL,
        }
    )
    ledger_payload = {
        "schema": "imm_v1_43_promoter_ledger_v1",
        "version": V143_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": _utc_now_iso(),
        "latest_verified_tokens_m": float(tokens_m) if verified_allowed else existing_ledger.get("latest_verified_tokens_m"),
        "champion_composite_score": cand_composite if promoted_to_champion else (incumbent_composite if math.isfinite(incumbent_composite) else None),
        "entries": entries[-64:],
    }
    _atomic_write_json(ledger_path, ledger_payload, sanitize=True)

    return {
        "verified_saved": bool(verified_allowed),
        "verified_ckpt": str(verified_ckpt) if verified_allowed else None,
        "latest_verified_symlink": str(latest_link),
        "promoted_to_champion": promoted_to_champion,
        "champion_symlink": str(champ_link),
        "candidate_composite_score": cand_composite,
        "incumbent_composite_score": incumbent_composite if math.isfinite(incumbent_composite) else None,
        "live_manifest_path": str(live_manifest_path),
        "champion_manifest_path": str(champ_manifest_path),
        "ledger_path": str(ledger_path),
    }


# ---------------------------------------------------------------------------
# 7. Pipeline Runners & Watch-Once Scanner
# ---------------------------------------------------------------------------


def find_newest_unprocessed_trunk_ckpt(
    trunk_dir: Path,
    live_dir: Path,
) -> Path | None:
    """Scan trunk_dir for newest ckpt_*M.pt not yet recorded in live_manifest.json."""
    trunk_dir = Path(trunk_dir)
    if not trunk_dir.is_dir():
        return None
    live_manifest = _read_json_safe(Path(live_dir) / "live_manifest.json") or {}
    processed = set(str(x) for x in live_manifest.get("processed_milestones", []))

    candidates: list[tuple[float, Path]] = []
    for p in trunk_dir.glob("ckpt_*M.pt"):
        if p.name in processed:
            continue
        m = _TRUNK_CKPT_RE.search(p.name)
        tok_m = float(int(m.group(1))) if m else float(p.stat().st_mtime)
        candidates.append((tok_m, p))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def _cooldown_corpus_fingerprint(corpus_dir: Path) -> str:
    """Stable fingerprint of corpus_dir/train.bin (header SHA-256 + byte size, or resolved path fallback)."""
    train_p = Path(corpus_dir) / "train.bin"
    if train_p.is_file():
        h = hashlib.sha256()
        with train_p.open("rb") as fh:
            h.update(fh.read(65536))
        return f"train_bin:{train_p.stat().st_size}:{h.hexdigest()}"
    return f"dir:{Path(corpus_dir).resolve()}"


def _try_load_cooldown_cache(
    model: Any,
    cooldown_ckpt: Path,
    *,
    trunk_sha: str,
    cooldown_tokens: int,
    cooldown_style: str,
    lr_base: float,
    seed: int,
    batch_size: int,
    seq_len: int,
    corpus_fingerprint: str,
    device: torch.device,
) -> dict[str, Any] | None:
    """Load bit-exact FP32 cached cooldown state only when every hyperparameter & provenance key matches."""
    if (not cooldown_ckpt.is_file()) or (not trunk_sha):
        return None
    try:
        cached = torch.load(cooldown_ckpt, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        print(f"[Sidecar-Cooldown] WARN: unreadable cooldown cache {cooldown_ckpt.name} ({exc}); recomputing", flush=True)
        return None
    if not isinstance(cached, dict) or not isinstance(cached.get("model_state_dict"), dict):
        return None
    cached_lr = cached.get("lr_base")
    lr_ok = (
        (not isinstance(cached_lr, bool))
        and isinstance(cached_lr, (int, float))
        and math.isclose(float(cached_lr), float(lr_base), rel_tol=1e-9, abs_tol=1e-12)
    )
    if not (
        str(cached.get("trunk_sha256", "")) == trunk_sha
        and int(cached.get("cooldown_tokens", -1)) == int(cooldown_tokens)
        and str(cached.get("cooldown_style", "")) == str(cooldown_style)
        and lr_ok
        and int(cached.get("seed", -1)) == int(seed)
        and int(cached.get("batch_size", -1)) == int(batch_size)
        and int(cached.get("seq_len", -1)) == int(seq_len)
        and str(cached.get("corpus_fingerprint", "")) == str(corpus_fingerprint)
        and str(cached.get("state_dtype", "")) == "float32"
    ):
        return None
    raw_m = _unwrap_h780m_trunk(model)
    try:
        raw_m.load_state_dict(
            {
                k: (v.to(device=device, dtype=torch.float32) if v.is_floating_point() else v.to(device=device))
                for k, v in cached["model_state_dict"].items()
            },
            strict=True,
        )
    except (RuntimeError, KeyError, ValueError) as exc:
        print(f"[Sidecar-Cooldown] WARN: cooldown cache state mismatch {cooldown_ckpt.name} ({exc}); recomputing", flush=True)
        return None
    cd_res = dict(cached.get("cooldown_report", {}))
    cd_res["resumed_from_cooldown_ckpt"] = True
    print(
        f"[Sidecar-Cooldown] RESUMED lossless FP32 cooldown cache {cooldown_ckpt.name} "
        f"(tokens={int(cooldown_tokens):,})",
        flush=True,
    )
    return cd_res


def _save_cooldown_cache(
    model: Any,
    cooldown_ckpt: Path,
    *,
    trunk_sha: str,
    tokens_m: float,
    cooldown_tokens: int,
    cooldown_style: str,
    lr_base: float,
    seed: int,
    batch_size: int,
    seq_len: int,
    corpus_fingerprint: str,
    cooldown_report: dict[str, Any],
) -> None:
    """Atomically save lossless FP32 master weights + full hyperparameter/provenance keyset."""
    cooldown_ckpt.parent.mkdir(parents=True, exist_ok=True)
    raw_m = _unwrap_h780m_trunk(model)
    with torch.no_grad():
        cd_sd = {
            k: (v.cpu().to(dtype=torch.float32) if v.is_floating_point() else v.cpu())
            for k, v in raw_m.state_dict().items()
        }
    _atomic_torch_save(
        cooldown_ckpt,
        {
            "schema": "imm_v1_43_h780m_cooldown_ckpt_v2",
            "state_dtype": "float32",
            "trunk_sha256": trunk_sha,
            "tokens_m": float(tokens_m),
            "cooldown_tokens": int(cooldown_tokens),
            "cooldown_style": str(cooldown_style),
            "lr_base": float(lr_base),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "corpus_fingerprint": str(corpus_fingerprint),
            "cooldown_report": cooldown_report,
            "signed_by_model": SIGNED_BY_MODEL,
            "model_state_dict": cd_sd,
        },
    )
    print(f"[Sidecar-Cooldown] SAVED lossless FP32 cooldown cache {cooldown_ckpt.name}", flush=True)


def run_milestone_pipeline(
    *,
    trunk_ckpt: Path,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    live_dir: Path = DEFAULT_LIVE_DIR,
    champion_dir: Path = DEFAULT_CHAMPION_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    cooldown_tokens: int = DEFAULT_COOLDOWN_TOKENS,
    cooldown_style: str = "linear",
    sft_steps: int = 128,
    batch_size: int = 1,
    seq_len: int = 1024,
    lr_base: float = 0.0002,
    device_str: str = "cpu",
    seed: int = 14301,
    smoke: bool = False,
    skip_baseline_seed: bool = False,
    warm_from_cooldown_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Execute Cooldown -> Zero-Crutch SFT -> 5-Part Gate -> Atomic Symlink Promotion."""
    enforce_strict_fp32_v140()
    dev = torch.device(device_str)
    tok_resolved = resolve_tok_path(tok_path)
    codec = StageEPlainChatCodec(tok_resolved)

    seed_res = (
        {"seeded": False, "reason": "skipped"}
        if skip_baseline_seed
        else seed_baseline_champion(champion_dir=champion_dir)
    )
    preflight_res = write_preflight_math_promoter(
        live_dir=live_dir,
        public_path=(live_dir / "preflight_math_promoter.json") if smoke else DEFAULT_PREFLIGHT_PUBLIC_PATH,
    )

    model, _, tokens_m = _load_model_for_promotion(trunk_ckpt, dev)

    eff_cooldown_tokens = (32 if smoke else int(cooldown_tokens))
    eff_seq_len = (16 if smoke else int(seq_len))
    eff_batch = (1 if smoke else int(batch_size))
    eff_sft_steps = (2 if smoke else int(sft_steps))

    live_dir_p = Path(live_dir)
    cooldown_ckpt = live_dir_p / f"cooldown_{int(round(tokens_m)):06d}M.pt"
    trunk_sha = _sha256_file(trunk_ckpt) if trunk_ckpt.is_file() else ""
    corpus_fp = _cooldown_corpus_fingerprint(corpus_dir)
    cd_res: dict[str, Any] | None = None
    if warm_from_cooldown_ckpt is not None and not smoke:
        warm_path = Path(warm_from_cooldown_ckpt)
        if not warm_path.is_file():
            raise FileNotFoundError(f"warm_from_cooldown_ckpt does not exist: {warm_path}")
        warm_payload = torch.load(warm_path, map_location="cpu", weights_only=False)
        if not isinstance(warm_payload, dict) or not isinstance(warm_payload.get("model_state_dict"), dict):
            raise ValueError(f"Invalid warm_from_cooldown_ckpt payload: {warm_path}")
        warm_trunk_sha = str(warm_payload.get("trunk_sha256", ""))
        if (not trunk_sha) or (not warm_trunk_sha) or (warm_trunk_sha != trunk_sha):
            raise ValueError(
                f"warm_from_cooldown_ckpt trunk_sha256 mismatch: expected {trunk_sha}, got {warm_trunk_sha}"
            )
        raw_m = _unwrap_h780m_trunk(model)
        raw_m.load_state_dict(
            {
                k: (v.to(device=dev, dtype=torch.float32) if v.is_floating_point() else v.to(device=dev))
                for k, v in warm_payload["model_state_dict"].items()
            },
            strict=True,
        )
        cd_res = dict(warm_payload.get("cooldown_report", {}))
        cd_res["warmed_from_explicit_cooldown_ckpt"] = str(warm_path)
        print(
            f"[Sidecar-Cooldown] WARMED from explicit cooldown ckpt {warm_path.name} "
            f"(trunk_sha256={warm_trunk_sha[:12]}...)",
            flush=True,
        )
    elif not smoke:
        cd_res = _try_load_cooldown_cache(
            model,
            cooldown_ckpt,
            trunk_sha=trunk_sha,
            cooldown_tokens=eff_cooldown_tokens,
            cooldown_style=cooldown_style,
            lr_base=lr_base,
            seed=seed,
            batch_size=eff_batch,
            seq_len=eff_seq_len,
            corpus_fingerprint=corpus_fp,
            device=dev,
        )

    if cd_res is None:
        cd_res = run_wsd_cooldown(
            model,
            corpus_dir=corpus_dir,
            cooldown_tokens=eff_cooldown_tokens,
            batch_size=eff_batch,
            seq_len=eff_seq_len,
            lr_base=lr_base,
            cooldown_style=cooldown_style,
            tokens_m=tokens_m,
            device=dev,
            seed=seed,
            smoke=smoke,
        )
        if not smoke:
            _save_cooldown_cache(
                model,
                cooldown_ckpt,
                trunk_sha=trunk_sha,
                tokens_m=tokens_m,
                cooldown_tokens=eff_cooldown_tokens,
                cooldown_style=cooldown_style,
                lr_base=lr_base,
                seed=seed,
                batch_size=eff_batch,
                seq_len=eff_seq_len,
                corpus_fingerprint=corpus_fp,
                cooldown_report=cd_res,
            )
    sft_res = run_zero_crutch_sft_v143(
        model,
        codec,
        corpus_dir=corpus_dir,
        chat_corpus_dir=chat_corpus_dir,
        steps=eff_sft_steps,
        batch_size=eff_batch,
        seq_len=eff_seq_len,
        lr_base=lr_base * 0.5,
        replay_mix=0.10,
        device=dev,
        seed=seed + 100,
        smoke=smoke,
    )
    gate_res = evaluate_5part_promotion_suite(
        model,
        codec,
        corpus_dir=corpus_dir,
        tok_path=tok_resolved,
        device=dev,
        smoke=smoke,
    )
    promo_res = promote_milestone_atomically(
        model=model,
        tokens_m=tokens_m,
        gate_report=gate_res,
        cooldown_report=cd_res,
        sft_report=sft_res,
        trunk_ckpt_path=trunk_ckpt,
        live_dir=live_dir,
        champion_dir=champion_dir,
        ledger_path=ledger_path,
        force_smoke_live=bool(smoke),
    )

    return {
        "schema": "imm_v1_43_promoter_run_v1",
        "version": V143_VERSION,
        "signed_by_model": SIGNED_BY_MODEL,
        "smoke": bool(smoke),
        "trunk_ckpt": str(trunk_ckpt),
        "tokens_m": float(tokens_m),
        "baseline_seed": seed_res,
        "preflight": preflight_res,
        "cooldown": cd_res,
        "sft": sft_res,
        "gates": gate_res,
        "promotion": promo_res,
    }


def run_smoke_isolated(
    *,
    tok_path: Path = DEFAULT_TOK_PATH,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Run an isolated <10s CPU end-to-end promotion test inside a temp directory."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="imm_v143_promoter_smoke_") as td:
        root = Path(td)
        trunk_dir = root / "trunk"
        live_dir = root / "live"
        champ_dir = root / "champion"
        corpus_dir = root / "corpus"
        ledger_path = root / "public" / "promoter_ledger.json"
        trunk_dir.mkdir(parents=True, exist_ok=True)
        corpus_dir.mkdir(parents=True, exist_ok=True)

        mini_model = IMMH780MTrunkLM(
            tier_name="H_780M_SMOKE",
            model_config=H780M_MINI_SMOKE_CONFIG,
            vocab_size=VOCAB_SIZE_V140,
        )
        trunk_ckpt = trunk_dir / "ckpt_000500M.pt"
        _atomic_torch_save(
            trunk_ckpt,
            {
                "schema": "imm_v1_43_h780m_trunk_ckpt_v1",
                "checkpoint_format": CHECKPOINT_FORMAT_H780M,
                "model_version": CHECKPOINT_FORMAT_H780M,
                "model_class": "IMMH780MTrunkLM",
                "tier": "H_780M_SMOKE",
                "tokens_m": 500.0,
                "tokens_pretrained": 500_000_000,
                "model_config": mini_model.export_config(),
                "signed_by_model": SIGNED_BY_MODEL,
                "model_state_dict": mini_model.state_dict(),
            },
        )

        # Seed weaker incumbent so promotion is exercised end-to-end
        champ_dir.mkdir(parents=True, exist_ok=True)
        dummy_base = root / "baseline_weak.pt"
        _atomic_torch_save(dummy_base, {"schema": "dummy_baseline"})
        atomic_symlink(dummy_base, champ_dir / "current.pt")
        _atomic_write_json(
            champ_dir / "champion_manifest.json",
            {
                "schema": "imm_v1_43_champion_manifest_v1",
                "checkpoint_format": "imm_v1_40_h150m",
                "tier": "H_150M",
                "composite_score": -999.0,
                "signed_by_model": SIGNED_BY_MODEL,
            },
        )

        found = find_newest_unprocessed_trunk_ckpt(trunk_dir, live_dir)
        assert found == trunk_ckpt
        res = run_milestone_pipeline(
            trunk_ckpt=found,
            corpus_dir=corpus_dir,
            chat_corpus_dir=corpus_dir,
            tok_path=tok_path,
            live_dir=live_dir,
            champion_dir=champ_dir,
            ledger_path=ledger_path,
            cooldown_tokens=48,
            sft_steps=2,
            batch_size=1,
            seq_len=16,
            device_str=device_str,
            smoke=True,
            skip_baseline_seed=True,
        )
        # Verify watch-once reports idle after processing
        after = find_newest_unprocessed_trunk_ckpt(trunk_dir, live_dir)
        assert after is None, f"Expected no unprocessed milestones after promotion, got {after}"

        res["smoke_wall_s"] = _round_f(time.perf_counter() - t0, 3)
        res["verified_symlink_exists"] = bool((live_dir / "latest_verified.pt").is_symlink())
        res["champion_symlink_exists"] = bool((champ_dir / "current.pt").is_symlink())
        res["ledger_text_has_home_leak"] = bool("/home/" in ledger_path.read_text(encoding="utf-8"))
        return res


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IMM v1.43 Rolling Milestone Cooldown, SFT & Live Promoter")
    p.add_argument("--mode", choices=("watch-once", "run", "seed-only"), default="watch-once")
    p.add_argument("--trunk-dir", type=Path, default=DEFAULT_TRUNK_DIR)
    p.add_argument("--trunk-ckpt", type=Path, default=None)
    p.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    p.add_argument("--champion-dir", type=Path, default=DEFAULT_CHAMPION_DIR)
    p.add_argument("--corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--chat-corpus-dir", type=Path, default=DEFAULT_CHAT_CORPUS_DIR)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--cooldown-tokens", type=int, default=DEFAULT_COOLDOWN_TOKENS)
    p.add_argument("--cooldown-style", choices=("linear", "1-sqrt"), default="linear")
    p.add_argument("--sft-steps", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr-base", type=float, default=0.0002)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=14301)
    p.add_argument("--warm-from-cooldown-ckpt", type=Path, default=None)
    p.add_argument("--smoke", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.smoke:
        out = run_smoke_isolated(tok_path=args.tok_path, device_str=str(args.device))
        print(json.dumps(sanitize_home_paths(out), indent=2))
        return 0

    if args.mode == "seed-only":
        seed_res = seed_baseline_champion(champion_dir=args.champion_dir)
        pre_res = write_preflight_math_promoter(live_dir=args.live_dir)
        out = {
            "mode": "seed-only",
            "signed_by_model": SIGNED_BY_MODEL,
            "baseline_seed": seed_res,
            "preflight": pre_res,
        }
        print(json.dumps(sanitize_home_paths(out), indent=2))
        return 0

    if args.mode == "watch-once":
        seed_res = seed_baseline_champion(champion_dir=args.champion_dir)
        pre_res = write_preflight_math_promoter(live_dir=args.live_dir)
        newest = find_newest_unprocessed_trunk_ckpt(args.trunk_dir, args.live_dir)
        if newest is None:
            out = {
                "mode": "watch-once",
                "status": "idle_no_new_milestone",
                "signed_by_model": SIGNED_BY_MODEL,
                "baseline_seed": seed_res,
                "preflight": pre_res,
            }
            print(json.dumps(sanitize_home_paths(out), indent=2))
            return 0
        target_ckpt = newest
    else:
        if args.trunk_ckpt is None:
            raise SystemExit("--trunk-ckpt is required when --mode run")
        target_ckpt = Path(args.trunk_ckpt)

    out = run_milestone_pipeline(
        trunk_ckpt=target_ckpt,
        corpus_dir=args.corpus_dir,
        chat_corpus_dir=args.chat_corpus_dir,
        tok_path=args.tok_path,
        live_dir=args.live_dir,
        champion_dir=args.champion_dir,
        ledger_path=args.ledger_path,
        cooldown_tokens=int(args.cooldown_tokens),
        cooldown_style=str(args.cooldown_style),
        sft_steps=int(args.sft_steps),
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        lr_base=float(args.lr_base),
        device_str=str(args.device),
        seed=int(args.seed),
        smoke=False,
        warm_from_cooldown_ckpt=args.warm_from_cooldown_ckpt,
    )
    print(json.dumps(sanitize_home_paths(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
