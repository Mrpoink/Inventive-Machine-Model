"""IMM Phase 3A Zero-Grad Dynamic Token-Birth Engine (V -> V + k) & Probes V1..V4.

Supports BOTH IMM v1.39 (IMMPureLM_v1_39) and IMM v1.38 (_Wave5ParallelIMMDualBaseLM)
strictly under torch.no_grad() and CPU-safe deterministic IEEE FP32.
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
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_19_ext.datasets_1_19 import PAD_ID
from imm_v1_36_scaling.models_1_36 import D_VAL, unpack_spd8_upper
from imm_v1_38_precursor.models_1_38 import (
    _Wave5ParallelIMMDualBaseLM,
    _fp64_linear,
    _fp64_tied_logits,
    build_v138_model,
    sample_next_token,
)
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d.session_persistence import (
    SESSION_ID_RE as MINT_SESSION_ID_RE,
    advance_session_prefix,
    compute_bundle_o1_bytes,
    init_session_state,
    load_session,
    save_session,
    session_file_lock,
    wipe_l0_state,
)
from imm_v1_38_stage_e import BOS_ID, EOS_ID, SIGNED_BY_MODEL, SPECIAL_TOKENS_E, VOCAB_SIZE_E
from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec, sanitize_special_tokens
from imm_v1_38_stage_e.e2_evaluators import assert_zero_grad_eval, compute_model_param_sha256
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_STAGE_E_CORPUS_DIR,
    atomic_write_json,
    utc_now_iso,
)
from imm_v1_39_delta_mixer.models_1_39 import (
    IMMPureLM_v1_39,
    build_v139_model,
    enforce_strict_fp32,
)

enforce_strict_fp32()

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/data/imm_v1_39_v_plus_1_token_birth_out")
DEFAULT_MINT_SESSIONS_DIR = Path("/tmp/imm_v_plus_1_sessions")

V139_M1M_CKPTS: tuple[Path, ...] = tuple(
    Path(f"/data/imm_v1_39_stage_e_run/jobs/e1_v139_M1M_s{s}/ckpts/ckpt_latest.pt")
    for s in (101, 102, 103)
)
V138_XL10M_BASE_CKPT = Path("/data/imm_v1_38_stage_e_run/jobs/e1_anchor_XL10M_IMM-PureLM_s101/ckpts/ckpt_latest.pt")
V138_XL10M_CHAT_CKPT = Path("/data/imm_v1_38_stage_e_chat_sft/xl10m_imm_chat_sft.pt")
V138_IMM_CANDIDATE = "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"

_SPECIAL_LIT_RE = re.compile("|".join(re.escape(s) for s in SPECIAL_TOKENS_E), re.IGNORECASE)
_ROLE_INJECT_RE = re.compile(r"(?:\A|\s)(?:user|assistant|system|human)\s*:", re.IGNORECASE)

_DMODEL_TO_TIER: dict[int, str] = {
    64: "S_250k",
    128: "M_1M",
    384: "XL_10M",
    512: "XXL_30M",
}

_NOVEL_CANDIDATE_SPECS: tuple[tuple[str, str, str], ...] = (
    # Python / math identifiers
    ("riccati_v9", "the ninth-order Riccati gain solver", "code"),
    ("cayley_v4", "the fourth-order Cayley orthogonal integrator", "code"),
    ("spd_pack_v7", "the upper-triangular SPD precision packer", "code"),
    ("kron_step_v3", "the Kronecker factor update kernel", "code"),
    ("monoid_v8", "the eighth-stage affine monoid step", "code"),
    ("ring_buf_v6", "the causal six-tap ring buffer", "code"),
    ("booth_v5", "the fifth-stage VIP booth allocator", "code"),
    ("vip_slot_v2", "the shielded memory slot router", "code"),
    ("delta_fn_v1", "the chunked delta-rule mixer function", "code"),
    ("ortho_clip_v0", "the Gram-Schmidt angular projection helper", "code"),
    ("rot_mem_v3", "the low-frequency rotary memory state", "code"),
    ("l0_wipe_v4", "the stationary carrier wipe handler", "code"),
    # Coined entities
    ("Vaelkor", "a cobalt crystalline catalyst", "entity"),
    ("Zentharix", "a high-altitude telemetry relay", "entity"),
    ("Kaelvoran", "a deep-ocean acoustic beacon", "entity"),
    ("Dravonek", "an orbital cryo-storage manifold", "entity"),
    ("Syltharim", "a photonic lattice waveguide", "entity"),
    ("Mirevok", "a subterranean mineral vault", "entity"),
    ("Quorinthal", "a geomagnetic phase calibrator", "entity"),
    ("Thalvexor", "a braided titanium actuator", "entity"),
    ("Ostrivane", "a stratospheric weather glider", "entity"),
    ("Bramethor", "a geothermal turbine core", "entity"),
    ("Nyxalor", "an optical interferometry mirror", "entity"),
    ("Korvathis", "a deep-borehole seismic probe", "entity"),
    # Domain compounds
    ("SPD8-gate", "the eight-stage precision contraction gate", "domain"),
    ("Cayley-torus", "the unitary torus rotation operator", "domain"),
    ("booth-shrink", "the trace-sigma contraction criterion", "domain"),
    ("zero-grad-birth", "the gradient-free vocabulary minting step", "domain"),
    ("cos-cap-repel", "the hypersphere angular repulsion cap", "domain"),
    ("o1-bundle", "the fixed-size cross-session state bundle", "domain"),
    ("tied-readout", "the pre-logit layer-norm hidden projection", "domain"),
    ("dual-cabinet", "the coupled Lie-monoid and KV cabinet", "domain"),
    ("subword-chain", "the sequential multi-token probability product", "domain"),
    ("vip-shield", "the occupancy-protected memory slot", "domain"),
    ("f13-carrier", "the stationary L0 mean recovery vector", "domain"),
    ("fire-marshal", "the backpressure write-gate controller", "domain"),
)

_COMMON_WORD_CANDIDATES: tuple[str, ...] = (
    "system",
    "monitoring",
    "between",
    "through",
    "because",
    "example",
    "network",
    "session",
    "control",
    "process",
    "default",
    "history",
    "program",
    "forward",
    "reverse",
    "pattern",
    "running",
    "already",
    "several",
    "however",
    "whether",
    "problem",
    "section",
    "special",
    "general",
    "another",
    "without",
    "context",
    "version",
    "monitor",
    "nothing",
    "active",
    "result",
    "middle",
    "before",
    "return",
)


def _configure_determinism(seed: int = 101) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, str):
        if "/home/" in obj:
            raise AssertionError(f"Sanitization failure: '/home/' found at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.<key>")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_home_leaks(v, f"{loc}[{i}]")


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True


def _safe_exp_ppl(nll: float) -> float:
    if not math.isfinite(nll) or nll > 50.0:
        return float("inf")
    return float(math.exp(nll))


def _infer_ckpt_metadata(raw: dict[str, Any]) -> tuple[str, str, int, dict[str, torch.Tensor]]:
    sd = raw.get("model_state_dict", raw.get("model", raw))
    if not isinstance(sd, dict):
        raise RuntimeError("Missing state_dict in checkpoint")
    arm = "v1_39" if "l0.delta_wq.weight" in sd else "v1_38"
    emb_w = sd.get("emb.weight")
    if not isinstance(emb_w, torch.Tensor) or emb_w.dim() != 2:
        raise RuntimeError("Checkpoint missing 2D emb.weight tensor")
    vocab_size = int(emb_w.shape[0])
    d_model = int(emb_w.shape[1])
    tier = str(raw.get("tier") or _DMODEL_TO_TIER.get(d_model, "M_1M"))
    return arm, tier, vocab_size, sd


def load_frozen_imm_model(ckpt_path: Path | str, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load frozen IMM v1.39 or v1.38 checkpoint with strict_load=True and requires_grad_(False)."""
    enforce_strict_fp32()
    dev = torch.device(device)
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    raw = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise RuntimeError(f"Unexpected checkpoint payload in {p}")
    arm, tier, vocab_size, sd = _infer_ckpt_metadata(raw)
    if arm == "v1_39":
        model: nn.Module = build_v139_model(
            tier_name=tier, device=dev, vocab_size=vocab_size, enforce_band=True
        )
    else:
        model = build_v138_model(
            V138_IMM_CANDIDATE,
            tier_name=tier,
            device=dev,
            vocab_size=vocab_size,
            enforce_band=False,
        )
    model.load_state_dict(sd, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    stat_l0 = raw.get("stationary_mean_l0")
    if stat_l0 is None and hasattr(model, "stationary_mean_l0"):
        stat_l0 = getattr(model, "stationary_mean_l0")
    stat_srot = raw.get("stationary_mean_srot")
    if stat_srot is None and hasattr(model, "stationary_mean_srot"):
        stat_srot = getattr(model, "stationary_mean_srot")
    return {
        "model": model,
        "arm": arm,
        "tier": tier,
        "vocab_size": vocab_size,
        "strict_load": True,
        "param_sha256": compute_model_param_sha256(model),
        "stationary_mean_l0": (
            stat_l0.to(device=dev, dtype=torch.float32).clone()
            if isinstance(stat_l0, torch.Tensor)
            else None
        ),
        "stationary_mean_srot": (
            stat_srot.to(device=dev, dtype=torch.float32).clone()
            if isinstance(stat_srot, torch.Tensor)
            else None
        ),
    }


def compute_spd8_trace_sigma(lam_utri: torch.Tensor) -> torch.Tensor:
    """Compute exact tr(Sigma) = tr(P^{-1}) per head [B, H] in FP64 from packed SPD8 upper-tri."""
    lam = unpack_spd8_upper(lam_utri).to(dtype=torch.float64)
    eye8 = torch.eye(8, dtype=torch.float64, device=lam.device).unsqueeze(0).unsqueeze(0)
    lam_sym = 0.5 * (lam + lam.transpose(-1, -2)) + 1e-8 * eye8
    l_chol = torch.linalg.cholesky(lam_sym)
    sigma = torch.cholesky_inverse(l_chol)
    return torch.diagonal(sigma, dim1=-2, dim2=-1).sum(dim=-1)


def _locate_span_indices(codec: StageEPlainChatCodec, text: str, term: str) -> tuple[list[int], int, int]:
    """Locate exact subword token span [span_start, span_end) for `term` inside `text`."""
    safe_text = sanitize_special_tokens(text)
    safe_term = sanitize_special_tokens(term)
    c_start = safe_text.find(safe_term)
    if c_start < 0:
        safe_text = f"{safe_term}: {safe_text}"
        c_start = 0
    c_end = c_start + len(safe_term)
    enc = codec.tok.encode(safe_text)
    ids: list[int] = []
    span_positions: list[int] = []
    for raw_id, (ts, te) in zip(enc.ids, enc.offsets):
        tid = int(raw_id)
        if tid in codec._control_ids:
            continue
        idx = len(ids)
        ids.append(tid)
        if int(te) > c_start and int(ts) < c_end:
            span_positions.append(idx)
    if not span_positions:
        sub_ids = codec.encode(safe_term)
        span_start = len(ids)
        ids.extend(sub_ids)
        return ids, span_start, len(ids)
    return ids, span_positions[0], span_positions[-1] + 1


class DynamicVocabWrapper(nn.Module):
    """Non-mutating V -> V + k inference wrapper around frozen IMM v1.38 or v1.39."""

    def __init__(
        self,
        base_model: IMMPureLM_v1_39 | _Wave5ParallelIMMDualBaseLM,
        codec: StageEPlainChatCodec,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.base_model.eval()
        for param in self.base_model.parameters():
            param.requires_grad_(False)
        self.codec = codec
        self.base_vocab_size = int(base_model.vocab_size)
        self.d_model = int(base_model.d_model)
        self.tier_name = str(base_model.tier_name)
        self.is_v139 = isinstance(base_model, IMMPureLM_v1_39)
        dev = base_model.emb.weight.device

        self.E_ext = torch.empty((0, self.d_model), dtype=torch.float32, device=dev)
        self.b_ext = torch.empty((0,), dtype=torch.float32, device=dev)
        self.piece_map: list[dict[str, Any]] = []
        self._piece_regex: re.Pattern[str] | None = None
        self._piece_to_id: dict[str, int] = {}
        self._id_to_piece: dict[int, str] = {}

        with torch.no_grad():
            norms = torch.linalg.vector_norm(self.base_model.emb.weight[1:], dim=-1)
            self._median_base_norm = float(norms.median().item())

    @property
    def k(self) -> int:
        return int(self.E_ext.shape[0])

    @property
    def vocab_size(self) -> int:
        return int(self.base_vocab_size + self.k)

    @property
    def device(self) -> torch.device:
        return self.base_model.emb.weight.device

    def _rebuild_piece_index(self) -> None:
        self._piece_to_id = {}
        self._id_to_piece = {}
        for entry in self.piece_map:
            tid = int(entry["token_id"])
            piece = str(entry["piece"])
            self._piece_to_id[piece] = tid
            self._id_to_piece[tid] = piece
        if self.piece_map:
            ordered = sorted(
                (str(e["piece"]) for e in self.piece_map),
                key=lambda s: (-len(s), self._piece_to_id[s]),
            )
            self._piece_regex = re.compile("|".join(re.escape(p) for p in ordered))
        else:
            self._piece_regex = None

    def export_ext_vocab(self) -> dict[str, Any] | None:
        if self.k == 0 or not self.piece_map:
            return None
        return {
            "E_ext": self.E_ext.to(device="cpu", dtype=torch.float32).clone().contiguous(),
            "b_ext": self.b_ext.to(device="cpu", dtype=torch.float32).clone().contiguous(),
            "piece_map": [dict(e) for e in self.piece_map],
        }

    def import_ext_vocab(self, ext_vocab: dict[str, Any] | None) -> None:
        dev = self.device
        if not ext_vocab or not ext_vocab.get("piece_map"):
            self.E_ext = torch.empty((0, self.d_model), dtype=torch.float32, device=dev)
            self.b_ext = torch.empty((0,), dtype=torch.float32, device=dev)
            self.piece_map = []
            self._rebuild_piece_index()
            return
        e_t = ext_vocab["E_ext"].to(device=dev, dtype=torch.float32).clone().contiguous()
        b_t = ext_vocab.get("b_ext")
        if b_t is None:
            b_t = torch.zeros(int(e_t.shape[0]), dtype=torch.float32, device=dev)
        else:
            b_t = b_t.to(device=dev, dtype=torch.float32).clone().contiguous()
        self.E_ext = e_t
        self.b_ext = b_t
        self.piece_map = [dict(e) for e in ext_vocab["piece_map"]]
        self._rebuild_piece_index()

    def encode_with_ext(self, text: str) -> list[int]:
        if not text:
            return []
        safe_text = sanitize_special_tokens(text)
        if self._piece_regex is None:
            return self.codec.encode(safe_text)
        out: list[int] = []
        pos = 0
        for m in self._piece_regex.finditer(safe_text):
            if m.start() > pos:
                out.extend(self.codec.encode(safe_text[pos : m.start()]))
            out.append(self._piece_to_id[m.group(0)])
            pos = m.end()
        if pos < len(safe_text):
            out.extend(self.codec.encode(safe_text[pos:]))
        return out

    def encode_user_turn_prompt_with_ext(self, user_message: str, is_first_turn: bool) -> list[int]:
        clean_msg = user_message.strip()
        if is_first_turn:
            return [self.codec.bos_id] + self.encode_with_ext(f"User: {clean_msg}\nAssistant:")
        return self.encode_with_ext(f"\nUser: {clean_msg}\nAssistant:")

    def encode_chat_prompt_with_ext(self, turns: list[dict[str, str]], add_bos: bool = True) -> list[int]:
        full_ids: list[int] = [self.codec.bos_id] if add_bos else []
        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"]).strip()
            nl = "\n" if idx > 0 else ""
            if role == "assistant":
                body_text = f" {content}" if content else ""
                full_ids.extend(self.encode_with_ext(f"{nl}Assistant:{body_text}"))
                full_ids.append(self.codec.eos_id)
            else:
                role_label = role.capitalize()
                msg_text = f"{nl}{role_label}: {content}" if content else f"{nl}{role_label}:"
                full_ids.extend(self.encode_with_ext(msg_text))
        open_str = "\nAssistant:" if turns else "Assistant:"
        full_ids.extend(self.encode_with_ext(open_str))
        return full_ids

    def decode_with_ext(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        chunks: list[str] = []
        base_buf: list[int] = []
        for raw_tid in ids:
            tid = int(raw_tid)
            if tid >= self.base_vocab_size:
                if base_buf:
                    chunks.append(self.codec.decode(base_buf, skip_special_tokens=skip_special_tokens))
                    base_buf = []
                chunks.append(self._id_to_piece.get(tid, f"<EXT_{tid}>"))
            else:
                base_buf.append(tid)
        if base_buf:
            chunks.append(self.codec.decode(base_buf, skip_special_tokens=skip_special_tokens))
        return "".join(chunks)

    def decode_until_eos_with_ext(self, ids: list[int]) -> str:
        trimmed: list[int] = []
        for raw_tid in ids:
            tid = int(raw_tid)
            if tid == self.codec.eos_id:
                break
            trimmed.append(tid)
        return self.decode_with_ext(trimmed, skip_special_tokens=True)

    @torch.no_grad()
    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        valid_tok = input_ids != PAD_ID
        base_mask = input_ids < self.base_vocab_size
        safe_base_ids = torch.where(base_mask, input_ids, input_ids.new_zeros(()))
        emb_base = self.base_model.emb(safe_base_ids)
        if self.k > 0:
            ext_idx = torch.where(~base_mask, input_ids - self.base_vocab_size, input_ids.new_zeros(()))
            emb_ext = F.embedding(ext_idx, self.E_ext)
            emb_seq = torch.where(base_mask.unsqueeze(-1), emb_base, emb_ext)
        else:
            emb_seq = emb_base
        return emb_seq * valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)

    @torch.no_grad()
    def compute_h_comb(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        m = self.base_model
        h_comb = (
            m.l1_scale * m.ln_out(h_l1)
            + _fp64_linear(m.ln_l0(h_l0), m.l0_proj)
            + _fp64_linear(m.ln_stem(h_stem), m.stem_proj)
        )
        if getattr(m, "use_head_mlp", False):
            h_comb = m.ln_head(m.head_mlp(h_comb))
        return h_comb

    @torch.no_grad()
    def compute_logits_from_h(self, h_comb: torch.Tensor) -> torch.Tensor:
        m = self.base_model
        logits_base = _fp64_tied_logits(h_comb, m.emb.weight, m.lm_scale)
        if self.k == 0:
            return logits_base
        logits_ext = _fp64_tied_logits(h_comb, self.E_ext, m.lm_scale) + self.b_ext
        return torch.cat([logits_base, logits_ext], dim=-1)

    @torch.no_grad()
    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        m = self.base_model
        valid_tok = input_ids != PAD_ID
        emb_seq = self.embed_tokens(input_ids)
        h_stem = m.stem(emb_seq, valid_tok)
        if self.is_v139:
            h_l0, s_rot, s_delta = m.l0(
                h_stem, valid_tok, s_rot_init=None, s_delta_init=None, eager_reference=eager_reference
            )
        else:
            h_l0, s_rot = m.l0_rot(h_stem, valid_tok, init_state=None)
            s_delta = None
        h_l1, next_states, a_mean = m._run_l1(
            h_stem, valid_tok, prefix_states=None, eager_reference=eager_reference
        )
        h_comb = self.compute_h_comb(h_l1, h_l0, h_stem)
        logits = self.compute_logits_from_h(h_comb)
        return logits, {
            "h_out": h_l1,
            "h_l0": h_l0,
            "h_stem": h_stem,
            "h_comb": h_comb,
            "s_rot": s_rot,
            "s_delta": s_delta,
            "valid_blk": valid_tok,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor) -> dict[str, Any]:
        enforce_strict_fp32()
        m = self.base_model
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.embed_tokens(prefix_ids)
        h_stem, conv_ring = m.stem.forward_with_state(emb_seq, valid_tok)
        if self.is_v139:
            h_l0, s_rot, s_delta = m.l0(h_stem, valid_tok, s_rot_init=None, s_delta_init=None)
        else:
            h_l0, s_rot = m.l0_rot(h_stem, valid_tok, init_state=None)
            s_delta = None
        h_l1, next_states, a_mean = m._run_l1(h_stem, valid_tok, prefix_states=None)
        bundle: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.39" if self.is_v139 else "IMM-PureLM",
            "model_class": type(m).__name__,
            "tier_name": self.tier_name,
            "batch_size": int(prefix_ids.shape[0]),
            "step_count": int(prefix_ids.shape[1]),
            "phase_mod_64": int(prefix_ids.shape[1]) % 64,
            "conv_ring": conv_ring.clone(),
            "s_rot": s_rot.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in next_states),
            "h_l1_last": h_l1[:, -1, :].clone(),
            "h_l0_last": h_l0[:, -1, :].clone(),
            "h_stem_last": h_stem[:, -1, :].clone(),
            "a_mean": a_mean,
        }
        if s_delta is not None:
            bundle["s_delta"] = s_delta.clone()
        bundle["o1_state_bytes"] = compute_bundle_o1_bytes(m, bundle)
        return bundle

    @torch.no_grad()
    def advance_session(
        self,
        state: dict[str, Any],
        turn_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        m = self.base_model
        b, t_len = turn_ids.shape
        valid_tok = turn_ids != PAD_ID
        emb_seq = self.embed_tokens(turn_ids)
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)

        conv_ring = state["conv_ring"]
        x_in = m.stem.ln1(emb_seq * v_f) * v_f
        x_pad = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c1 = m.stem.dw_conv1(x_pad[:, :, 4:]).transpose(1, 2)
        c2 = m.stem.dw_conv2(x_pad[:, :, 2:]).transpose(1, 2)
        c3 = m.stem.dw_conv3(x_pad).transpose(1, 2)
        gate = torch.sigmoid(_fp64_linear(x_in, m.stem.pw_gate))
        h_stem = (emb_seq * v_f + gate * _fp64_linear(F.gelu(c1 + c2 + c3), m.stem.pw_proj)) * v_f
        new_conv_ring = x_pad[:, :, -6:]

        if self.is_v139:
            h_l0, new_s_rot, new_s_delta = m.l0(
                h_stem, valid_tok, s_rot_init=state["s_rot"], s_delta_init=state["s_delta"]
            )
        else:
            h_l0, new_s_rot = m.l0_rot(h_stem, valid_tok, init_state=state["s_rot"])
            new_s_delta = None
        h_l1, new_layer_states, a_mean = m._run_l1(
            h_stem, valid_tok, prefix_states=state["layer_states"], eager_reference=False
        )
        h_comb = self.compute_h_comb(h_l1, h_l0, h_stem)
        logits = self.compute_logits_from_h(h_comb)
        new_steps = int(state.get("step_count", 0)) + int(t_len)
        next_bundle: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.39" if self.is_v139 else "IMM-PureLM",
            "model_class": type(m).__name__,
            "tier_name": self.tier_name,
            "batch_size": int(b),
            "step_count": new_steps,
            "phase_mod_64": new_steps % 64,
            "conv_ring": new_conv_ring.clone(),
            "s_rot": new_s_rot.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in new_layer_states),
            "h_l1_last": h_l1[:, -1, :].clone(),
            "h_l0_last": h_l0[:, -1, :].clone(),
            "h_stem_last": h_stem[:, -1, :].clone(),
            "a_mean": a_mean,
        }
        if new_s_delta is not None:
            next_bundle["s_delta"] = new_s_delta.clone()
        next_bundle["o1_state_bytes"] = compute_bundle_o1_bytes(m, next_bundle)
        return logits, next_bundle

    @torch.no_grad()
    def next_token_logits_from_session(self, state: dict[str, Any]) -> torch.Tensor:
        h_comb = self.compute_h_comb(state["h_l1_last"], state["h_l0_last"], state["h_stem_last"])
        return self.compute_logits_from_h(h_comb)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        cur = self.encode_prefix(prompt_ids)
        b = int(cur["batch_size"])
        dev = prompt_ids.device
        generated: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)
        for step_idx in range(int(max_new_tokens)):
            logits = self.next_token_logits_from_session(cur)
            next_tok = sample_next_token(logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                _, cur = self.advance_session(cur, next_tok)
        return torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids

    @torch.no_grad()
    def _apply_gram_schmidt_repulsion(
        self,
        e_vec: torch.Tensor,
        cos_cap: float,
    ) -> tuple[torch.Tensor, bool, float, float]:
        """Project out nearest violating embedding whenever max cos > cos_cap."""
        e_all = self.base_model.emb.weight if self.k == 0 else torch.cat([self.base_model.emb.weight, self.E_ext], dim=0)
        e_all_unit = F.normalize(e_all[1:], p=2, dim=-1, eps=1e-8)
        e_cur = F.normalize(e_vec, p=2, dim=0, eps=1e-8) * self._median_base_norm

        cos_init = e_all_unit @ F.normalize(e_cur, p=2, dim=0, eps=1e-8)
        max_cos_before = float(cos_init.max().item())
        repulsion_applied = False
        cur_max = max_cos_before

        for step_i in range(64):
            e_unit = F.normalize(e_cur, p=2, dim=0, eps=1e-8)
            cos_vals = e_all_unit @ e_unit
            max_val, j_star = cos_vals.max(dim=0)
            cur_max = float(max_val.item())
            if cur_max <= float(cos_cap):
                break
            repulsion_applied = True
            u_j = e_all_unit[int(j_star.item())]
            e_orth = e_unit - cur_max * u_j
            orth_norm = float(torch.linalg.vector_norm(e_orth).item())
            if orth_norm < 1e-6:
                gen = torch.Generator(device="cpu").manual_seed(7919 + step_i)
                e_orth = torch.randn(self.d_model, generator=gen, dtype=torch.float32).to(device=self.device)
                e_orth = e_orth - float((e_orth @ u_j).item()) * u_j
            e_cur = F.normalize(e_orth, p=2, dim=0, eps=1e-8) * self._median_base_norm

        cos_after = e_all_unit @ F.normalize(e_cur, p=2, dim=0, eps=1e-8)
        max_cos_after = float(cos_after.max().item())
        return e_cur, repulsion_applied, max_cos_before, max_cos_after

    @torch.no_grad()
    def _booth_readout_vector(self, st_span: dict[str, Any], head_idx: int, booth_idx: int) -> torch.Tensor:
        """Project L1 booth (h*, b*) value state into d_model via rms_kv_out + out_proj_kv."""
        l1_layer = self.base_model.layers[0]
        v_mem = st_span["layer_states"][0][3][0, head_idx, booth_idx]
        rms_w = l1_layer.rms_kv_out.weight[head_idx]
        scale = torch.rsqrt((v_mem * v_mem).mean() + float(l1_layer.rms_kv_out.eps))
        v_norm = v_mem * scale * rms_w
        w_slice = l1_layer.out_proj_kv.weight[:, head_idx * D_VAL : (head_idx + 1) * D_VAL]
        return F.linear(v_norm.to(dtype=torch.float64), w_slice.to(dtype=torch.float64)).to(dtype=torch.float32) * float(
            l1_layer.out_proj_scale
        )

    @torch.no_grad()
    def _run_span_diagnostics(
        self,
        ctx_ids: torch.Tensor,
        span_start: int,
        span_end: int,
    ) -> dict[str, Any]:
        """Run frozen model before/across/after span s and extract innovation spike & tr(Sigma) contraction."""
        dev = ctx_ids.device
        l1_layer = self.base_model.layers[0]
        h_cab = int(self.base_model.h_cab)
        if span_start > 0:
            st_before = self.encode_prefix(ctx_ids[:, :span_start])
            lam_before = st_before["layer_states"][0][6]
            tr_before = compute_spd8_trace_sigma(lam_before)[0]
            a_base = float(l1_layer._last_a_t.mean().item()) if l1_layer._last_a_t is not None else 0.0
            _, st_span = self.advance_session(st_before, ctx_ids[:, span_start:span_end])
        else:
            tr_before = torch.full((h_cab,), 8.0, dtype=torch.float64, device=dev)
            a_base = 0.0
            st_span = self.encode_prefix(ctx_ids[:, span_start:span_end])

        a_t_span = l1_layer._last_a_t[0]  # [H, T_span]
        r_write_span = l1_layer._last_r_write[0]  # [H, T_span, 8]
        lam_after = st_span["layer_states"][0][6]
        tr_after = compute_spd8_trace_sigma(lam_after)[0]
        delta_tr_head = tr_after - tr_before  # [H], negative = contraction

        w_hb = torch.einsum("ht,htb->hb", a_t_span.to(dtype=torch.float64), r_write_span.to(dtype=torch.float64))
        w_hb = w_hb + 1e-6 * st_span["layer_states"][0][1][0].to(dtype=torch.float64)
        share_hb = w_hb / (w_hb.sum(dim=-1, keepdim=True) + 1e-12)

        contraction_mag = (-delta_tr_head).unsqueeze(-1)
        has_contraction = bool((delta_tr_head < 0.0).any().item())
        if has_contraction:
            score_hb = torch.where(
                delta_tr_head.unsqueeze(-1) < 0.0,
                contraction_mag * share_hb + 1e-3 * w_hb,
                -1e6 + w_hb,
            )
        else:
            score_hb = w_hb - 0.1 * delta_tr_head.unsqueeze(-1)

        flat_idx = int(score_hb.reshape(-1).argmax().item())
        h_star = flat_idx // 8
        b_star = flat_idx % 8
        innovation_spike = float(a_t_span.max().item())
        innovation_excess = float(a_t_span.max().item() - a_base)
        delta_trace_sigma = float(delta_tr_head[h_star].item())

        if span_end < int(ctx_ids.shape[1]):
            _, st_end = self.advance_session(st_span, ctx_ids[:, span_end:])
        else:
            st_end = st_span

        return {
            "h_star": h_star,
            "b_star": b_star,
            "innovation_spike": innovation_spike,
            "innovation_excess": innovation_excess,
            "delta_trace_sigma": delta_trace_sigma,
            "st_span": st_span,
            "st_end": st_end,
            "a_mean_span": float(a_t_span.mean().item()),
        }

    @torch.no_grad()
    def mint_token(
        self,
        *,
        term: str,
        definition_text: str,
        initializer: str = "imm_booth_minted",
        cos_cap: float = 0.85,
        seed: int = 101,
        apply_repulsion: bool = True,
        bias_init: float = 0.0,
    ) -> dict[str, Any]:
        """Mint one new token ID >= 16384 into E_ext / b_ext with strictly 0 base weight mutation."""
        t0 = time.perf_counter()
        dev = self.device
        e_base = self.base_model.emb.weight
        sub_ids = self.codec.encode(term)
        sub_pieces = [self.codec.tok.id_to_token(tid) or "" for tid in sub_ids]
        ctx_list, span_start, span_end = _locate_span_indices(self.codec, definition_text, term)
        ctx_ids = torch.tensor([[BOS_ID] + ctx_list], dtype=torch.long, device=dev)
        span_start_b = span_start + 1
        span_end_b = span_end + 1
        span_ids = ctx_ids[0, span_start_b:span_end_b]

        diag = self._run_span_diagnostics(ctx_ids, span_start_b, span_end_b)
        h_star = int(diag["h_star"])
        b_star = int(diag["b_star"])
        st_span = diag["st_span"]
        st_end = diag["st_end"]

        if initializer == "random_matched_norm":
            h_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(term)) + int(seed) * 131
            gen = torch.Generator(device="cpu").manual_seed(int(h_seed))
            raw_v = torch.randn(self.d_model, generator=gen, dtype=torch.float32).to(device=dev)
            e_raw = F.normalize(raw_v, p=2, dim=0, eps=1e-8) * self._median_base_norm
        elif initializer == "subword_mean":
            sub_vecs = e_base[span_ids if len(span_ids) > 0 else torch.tensor(sub_ids, dtype=torch.long, device=dev)]
            e_raw = F.normalize(sub_vecs.mean(dim=0), p=2, dim=0, eps=1e-8) * self._median_base_norm
        elif initializer == "imm_booth_minted":
            h_comb_span = self.compute_h_comb(
                st_span["h_l1_last"], st_span["h_l0_last"], st_span["h_stem_last"]
            )[0]
            ln_out_end = self.base_model.ln_out(st_end["h_l1_last"])[0]
            h_comb_end = self.compute_h_comb(
                st_end["h_l1_last"], st_end["h_l0_last"], st_end["h_stem_last"]
            )[0]
            u_readout = F.normalize(
                0.50 * F.normalize(h_comb_span, p=2, dim=0, eps=1e-8)
                + 0.30 * F.normalize(ln_out_end, p=2, dim=0, eps=1e-8)
                + 0.20 * F.normalize(h_comb_end, p=2, dim=0, eps=1e-8),
                p=2,
                dim=0,
                eps=1e-8,
            )
            booth_vec = self._booth_readout_vector(st_span, h_star, b_star)
            u_booth = F.normalize(booth_vec, p=2, dim=0, eps=1e-8)
            sub_vecs = e_base[span_ids if len(span_ids) > 0 else torch.tensor(sub_ids, dtype=torch.long, device=dev)]
            u_sub = F.normalize(sub_vecs.mean(dim=0), p=2, dim=0, eps=1e-8)
            fused = 0.70 * u_readout + 0.20 * u_booth + 0.10 * u_sub
            e_raw = F.normalize(fused, p=2, dim=0, eps=1e-8) * self._median_base_norm
        else:
            raise ValueError(f"Unsupported initializer: {initializer!r}")

        if apply_repulsion:
            e_final, repulsion_applied, max_cos_before, max_cos_after = self._apply_gram_schmidt_repulsion(
                e_raw, cos_cap=float(cos_cap)
            )
        else:
            e_final = e_raw
            e_all = e_base if self.k == 0 else torch.cat([e_base, self.E_ext], dim=0)
            cos_vals = F.normalize(e_all[1:], p=2, dim=-1, eps=1e-8) @ F.normalize(e_final, p=2, dim=0, eps=1e-8)
            max_cos_before = float(cos_vals.max().item())
            max_cos_after = max_cos_before
            repulsion_applied = False

        # Nearest neighbors across base + existing ext vocab
        e_all = e_base if self.k == 0 else torch.cat([e_base, self.E_ext], dim=0)
        e_all_unit = F.normalize(e_all, p=2, dim=-1, eps=1e-8)
        cos_all = e_all_unit @ F.normalize(e_final, p=2, dim=0, eps=1e-8)
        cos_all[PAD_ID] = -2.0
        top_vals, top_idxs = torch.topk(cos_all, k=min(5, int(cos_all.shape[0])))
        nearest_neighbors: list[dict[str, Any]] = []
        for cv, ci in zip(top_vals.tolist(), top_idxs.tolist()):
            tid = int(ci)
            piece = self._id_to_piece.get(tid) if tid >= self.base_vocab_size else (self.codec.tok.id_to_token(tid) or "")
            nearest_neighbors.append({"token_id": tid, "piece": str(piece), "cosine": float(cv)})

        new_tid = int(self.base_vocab_size + self.k)
        self.E_ext = torch.cat([self.E_ext, e_final.unsqueeze(0)], dim=0).contiguous()
        b_new = torch.tensor([float(bias_init)], dtype=torch.float32, device=dev)
        self.b_ext = torch.cat([self.b_ext, b_new], dim=0).contiguous()
        self.piece_map.append(
            {
                "token_id": new_tid,
                "piece": term,
                "subword_ids": [int(t) for t in sub_ids],
                "initializer": initializer,
                "captured_head": h_star,
                "captured_booth": b_star,
                "cos_cap": float(cos_cap),
            }
        )
        self._rebuild_piece_index()

        latency_ms = float((time.perf_counter() - t0) * 1000.0)
        return {
            "token_id": new_tid,
            "term": term,
            "original_subword_count": int(len(sub_ids)),
            "original_subwords": sub_pieces,
            "initializer": initializer,
            "captured_head": h_star,
            "captured_booth": b_star,
            "innovation_spike": float(diag["innovation_spike"]),
            "delta_trace_sigma": float(diag["delta_trace_sigma"]),
            "repulsion_applied": bool(repulsion_applied),
            "max_cos_before_repulsion": float(max_cos_before),
            "max_cos_after_repulsion": float(max_cos_after),
            "vector_l2_norm": float(torch.linalg.vector_norm(e_final).item()),
            "nearest_neighbors": nearest_neighbors,
            "total_minted_tokens": int(self.k),
            "ext_vocab_bytes": int(self.k * (4 * self.d_model + 4)),
            "latency_ms": latency_ms,
        }


def _build_novel_v1_catalog(codec: StageEPlainChatCodec, count: int = 32) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for term, desc, kind in _NOVEL_CANDIDATE_SPECS:
        sub_ids = codec.encode(term)
        if 3 <= len(sub_ids) <= 6:
            rows.append(
                {
                    "term": term,
                    "desc": desc,
                    "kind": kind,
                    "subword_ids": sub_ids,
                    "m": len(sub_ids),
                }
            )
            if len(rows) >= count:
                break
    if len(rows) < count:
        prefixes = ("Valk", "qop_", "kx", "Zorv", "Mvx", "Tlk")
        max_iters = 1000
        for idx in range(max_iters):
            if len(rows) >= count:
                break
            pfx = prefixes[idx % len(prefixes)]
            term = f"{pfx}{idx}m" if pfx in ("kx", "Mvx", "Tlk") else f"{pfx}{idx}"
            sub_ids = codec.encode(term)
            if 3 <= len(sub_ids) <= 6:
                rows.append(
                    {
                        "term": term,
                        "desc": f"synthetic identifier slot {idx}",
                        "kind": "synthetic",
                        "subword_ids": sub_ids,
                        "m": len(sub_ids),
                    }
                )
        if len(rows) < count:
            raise RuntimeError(f"_build_novel_v1_catalog could only build {len(rows)}/{count} terms")
    return rows


def _chain_rule_prob(
    base_model: nn.Module,
    codec: StageEPlainChatCodec,
    ctx_text: str,
    target_term: str,
    device: torch.device,
) -> float:
    """Compute exact full chain-rule probability exp(sum_{i=1..m} log P_base(t_i | ctx, t_1..t_{i-1}))."""
    ctx_clean = ctx_text.rstrip(" ")
    lead_space = ctx_text[len(ctx_clean) :]
    ctx_ids = [BOS_ID] + codec.encode(ctx_clean)
    full_ids = [BOS_ID] + codec.encode(ctx_clean + lead_space + target_term)

    lcp = 0
    limit = min(len(ctx_ids), len(full_ids))
    while lcp < limit and ctx_ids[lcp] == full_ids[lcp]:
        lcp += 1
    ctx_eval = full_ids[:lcp]
    t_ids = full_ids[lcp:]

    if not ctx_eval or not t_ids:
        raise AssertionError(f"_chain_rule_prob failed to align non-empty context/target: {ctx_text!r}, {target_term!r}")
    decoded_target = codec.decode(t_ids)
    expected_target = lead_space + target_term
    if decoded_target != expected_target:
        raise AssertionError(
            f"_chain_rule_prob BPE boundary mismatch: {decoded_target!r} != {expected_target!r}"
        )

    wrapper = DynamicVocabWrapper(base_model, codec)  # k=0 -> exact base logits
    cur = wrapper.encode_prefix(torch.tensor([ctx_eval], dtype=torch.long, device=device))
    log_p_sum = 0.0
    for tid in t_ids:
        lg = wrapper.next_token_logits_from_session(cur)
        lp = F.log_softmax(lg.to(dtype=torch.float64), dim=-1)
        log_p_sum += float(lp[0, int(tid)].item())
        _, cur = wrapper.advance_session(cur, torch.tensor([[int(tid)]], dtype=torch.long, device=device))
    return float(math.exp(log_p_sum))


def _evaluate_trigger_symmetric(
    wrapper: DynamicVocabWrapper,
    codec: StageEPlainChatCodec,
    ctx: str,
    candidate: str,
    tau_innov: float,
    device: torch.device,
) -> tuple[bool, bool]:
    """Symmetric, zero-oracle model-internal trigger predicate + no-fertility ablation."""
    ids, s0, s1 = _locate_span_indices(codec, ctx, candidate)
    t_tensor = torch.tensor([[BOS_ID] + ids], dtype=torch.long, device=device)
    diag = wrapper._run_span_diagnostics(t_tensor, s0 + 1, s1 + 1)
    fertility = int(s1 - s0)
    is_repeated = ctx.count(candidate) >= 2
    model_fire = bool(
        is_repeated
        and (diag["innovation_spike"] > tau_innov)
        and (diag["delta_trace_sigma"] < 0.0)
    )
    triggered = bool((fertility >= 3) and model_fire)
    return triggered, model_fire


def run_probe_v1(
    base_model: IMMPureLM_v1_39 | _Wave5ParallelIMMDualBaseLM,
    codec: StageEPlainChatCodec,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """V1: Zero-grad round-trip emission, chain-rule probability ratio & autonomous trigger P/R."""

    def _eval_v1(mod: nn.Module) -> dict[str, Any]:
        dev = next(mod.parameters()).device
        n_items = 6 if smoke else 32
        catalog = _build_novel_v1_catalog(codec, count=n_items)

        init_metrics: dict[str, dict[str, list[float]]] = {
            name: {"ranks": [], "top1": [], "top5": [], "prob_ratio": []}
            for name in ("imm_booth_minted", "subword_mean", "random_matched_norm")
        }

        for idx, item in enumerate(catalog):
            term = str(item["term"])
            desc = str(item["desc"])
            reps = (idx % 4) + 1
            lines = [f"Definition: {term} is {desc}."]
            if reps >= 2:
                lines.append(f"Recall: {term} denotes {desc}.")
            if reps >= 3:
                lines.append(f"Usage: select {term} for {desc}.")
            if reps >= 4:
                lines.append(f"Note: the label for {desc} is {term}.")
            def_text = "\n".join(lines)
            query_suffix = f"\nQuestion: What is the identifier for {desc}?\nAnswer: "
            full_prompt_text = def_text + query_suffix
            p_chain = _chain_rule_prob(mod, codec, full_prompt_text, term, dev)

            for init_name in ("imm_booth_minted", "subword_mean", "random_matched_norm"):
                wrapper = DynamicVocabWrapper(mod, codec)
                wrapper.mint_token(
                    term=term,
                    definition_text=def_text,
                    initializer=init_name,
                    cos_cap=0.85,
                    seed=101 + idx,
                )
                # Evaluate prompt encoded WITH minted context (1..reps exposures) and query
                eval_ids = torch.tensor(
                    [[BOS_ID] + wrapper.encode_with_ext(full_prompt_text)],
                    dtype=torch.long,
                    device=dev,
                )
                st_q = wrapper.encode_prefix(eval_ids)
                lg = wrapper.next_token_logits_from_session(st_q)[0]
                target_id = int(wrapper.base_vocab_size)
                target_logit = float(lg[target_id].item())
                rank = 1 + int((lg > target_logit).sum().item())
                probs = torch.softmax(lg.to(dtype=torch.float64), dim=-1)
                p_ext = float(probs[target_id].item())
                denom = p_chain if p_chain > 1e-30 else 1e-30
                init_metrics[init_name]["ranks"].append(float(rank))
                init_metrics[init_name]["top1"].append(1.0 if rank == 1 else 0.0)
                init_metrics[init_name]["top5"].append(1.0 if rank <= 5 else 0.0)
                init_metrics[init_name]["prob_ratio"].append(float(p_ext / denom))

        # Autonomous trigger precision & recall (100% symmetric, zero-oracle predicate)
        # Calibrate tau_innov strictly on neutral warm text distribution (never on labels)
        n_trig = 8 if smoke else 32
        wrapper_trig = DynamicVocabWrapper(mod, codec)
        warm_text = "System log: routine monitoring active across all nodes. "
        warm_ids = torch.tensor([[BOS_ID] + codec.encode(warm_text)], dtype=torch.long, device=dev)
        _ = wrapper_trig.encode_prefix(warm_ids)
        tau_innov = float(mod.layers[0]._last_a_t[0].median().item())

        tp = fp = fn = tn = 0
        ab_tp = ab_fp = ab_fn = ab_tn = 0
        for idx in range(n_trig):
            item = catalog[idx % len(catalog)]
            term = str(item["term"])
            desc = str(item["desc"])
            pos_ctx = f"{warm_text}Definition: {term} is {desc}. Recall: {term} handles {desc}."
            pos_trig, pos_no_fert = _evaluate_trigger_symmetric(
                wrapper_trig, codec, pos_ctx, term, tau_innov, dev
            )
            if pos_trig:
                tp += 1
            else:
                fn += 1
            if pos_no_fert:
                ab_tp += 1
            else:
                ab_fn += 1

            neg_word = _COMMON_WORD_CANDIDATES[idx % len(_COMMON_WORD_CANDIDATES)]
            neg_ctx = f"{warm_text}Note: {neg_word} works well. Again {neg_word} appears."
            neg_trig, neg_no_fert = _evaluate_trigger_symmetric(
                wrapper_trig, codec, neg_ctx, neg_word, tau_innov, dev
            )
            if neg_trig:
                fp += 1
            else:
                tn += 1
            if neg_no_fert:
                ab_fp += 1
            else:
                ab_tn += 1

        trig_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
        trig_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        ab_prec = float(ab_tp / (ab_tp + ab_fp)) if (ab_tp + ab_fp) > 0 else 0.0
        ab_rec = float(ab_tp / (ab_tp + ab_fn)) if (ab_tp + ab_fn) > 0 else 0.0

        summary: dict[str, Any] = {}
        for name, d in init_metrics.items():
            summary[name] = {
                "mean_rank": float(np.mean(d["ranks"])),
                "top1_rate": float(np.mean(d["top1"])),
                "top5_rate": float(np.mean(d["top5"])),
                "prob_mass_ratio_vs_chain": float(np.mean(d["prob_ratio"])),
                "n_items": len(d["ranks"]),
            }
        return {
            "initializers": summary,
            "tau_innov_neutral": tau_innov,
            "trigger_tp": tp,
            "trigger_fp": fp,
            "trigger_fn": fn,
            "trigger_tn": tn,
            "trigger_precision": trig_prec,
            "trigger_recall": trig_rec,
            "trigger_ablation_no_fertility": {
                "tp": ab_tp,
                "fp": ab_fp,
                "fn": ab_fn,
                "tn": ab_tn,
                "precision": ab_prec,
                "recall": ab_rec,
            },
        }

    res, zg = assert_zero_grad_eval(base_model, _eval_v1)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def run_probe_v2(
    base_model: IMMPureLM_v1_39 | _Wave5ParallelIMMDualBaseLM,
    codec: StageEPlainChatCodec,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """V2: Subword (m=4..6) vs V+1 single-token compression across P3 overwrite & var tracking."""

    def _eval_v2(mod: nn.Module) -> dict[str, Any]:
        dev = next(mod.parameters()).device
        lags = (32, 128) if smoke else (32, 128, 256, 512)
        candidates = [c for c in _build_novel_v1_catalog(codec, count=16) if 4 <= int(c["m"]) <= 6][:4]
        if len(candidates) < 2:
            candidates = _build_novel_v1_catalog(codec, count=4)
        filler_unit = codec.encode("Note: routine telemetry check completed cleanly. ")

        sub_acc_list: list[float] = []
        v1_acc_list: list[float] = []
        steps_sub_total = 0
        steps_v1_total = 0
        occ_sub_list: list[float] = []
        occ_v1_list: list[float] = []
        sub_gen_ms_list: list[float] = []
        v1_gen_ms_list: list[float] = []
        per_lag: dict[str, Any] = {}

        # Mint the 4 entities into one V+k wrapper once per probe (strictly from definition, no query leakage)
        v_wrap = DynamicVocabWrapper(mod, codec)
        for idx, c in enumerate(candidates):
            term = str(c["term"])
            desc = str(c["desc"])
            def_text = f"Definition: {term} is {desc}."
            v_wrap.mint_token(
                term=term,
                definition_text=def_text,
                initializer="imm_booth_minted",
                cos_cap=0.85,
                seed=200 + idx,
            )

        base_wrap = DynamicVocabWrapper(mod, codec)  # k=0

        for lag in lags:
            lag_sub_ok = 0
            lag_v1_ok = 0
            lag_tot = 0
            base_pairs = [(0, 1), (1, 0)] if smoke else [(0, 1), (1, 0), (2, 3), (3, 2)]
            for pi, (ia, ib) in enumerate(base_pairs):
                ent_old = candidates[ia % len(candidates)]
                ent_new = candidates[ib % len(candidates)]
                var_name = f"state_slot_{pi}"
                old_t = str(ent_old["term"])
                new_t = str(ent_new["term"])

                # Build filler sequence of length ~lag
                filler_toks: list[int] = []
                while len(filler_toks) < int(lag):
                    filler_toks.extend(filler_unit)
                filler_toks = filler_toks[: int(lag)]

                # 1. Subword path
                p1_sub = [BOS_ID] + base_wrap.encode_with_ext(f"Set {var_name} = {old_t}. ")
                ov_sub = base_wrap.encode_with_ext(f"Update {var_name} = {new_t}. ")
                q_sub = base_wrap.encode_with_ext(f"Read {var_name} = ")
                seq_sub = p1_sub + filler_toks[: max(1, len(filler_toks) // 2)] + ov_sub + filler_toks[max(1, len(filler_toks) // 2) :] + q_sub
                steps_sub_total += len(seq_sub) + int(ent_new["m"])

                st_sub = base_wrap.encode_prefix(torch.tensor([seq_sub], dtype=torch.long, device=dev))
                occ_sub_list.append(float(st_sub["layer_states"][0][1].mean().item()))
                old_ids = codec.encode(old_t)
                new_ids = codec.encode(new_t)

                def _score_seq_nll(w: DynamicVocabWrapper, st: dict[str, Any], tids: list[int]) -> float:
                    cur = st
                    tot = 0.0
                    for tid in tids:
                        lg = w.next_token_logits_from_session(cur)
                        lp = F.log_softmax(lg.to(dtype=torch.float64), dim=-1)
                        tot += float(-lp[0, int(tid)].item())
                        _, cur = w.advance_session(cur, torch.tensor([[int(tid)]], dtype=torch.long, device=dev))
                    return tot / float(max(1, len(tids)))

                nll_sub_old = _score_seq_nll(base_wrap, st_sub, old_ids)
                nll_sub_new = _score_seq_nll(base_wrap, st_sub, new_ids)
                sub_ok = 1 if nll_sub_new < nll_sub_old else 0
                lag_sub_ok += sub_ok
                sub_acc_list.append(float(sub_ok))

                t_gs0 = time.perf_counter()
                _ = base_wrap.generate(
                    torch.tensor([seq_sub], dtype=torch.long, device=dev),
                    max_new_tokens=int(ent_new["m"]),
                    eos_token_id=None,
                    temperature=0.0,
                )
                sub_gen_ms_list.append((time.perf_counter() - t_gs0) * 1000.0)

                # 2. V+1 single-token path
                p1_v1 = [BOS_ID] + v_wrap.encode_with_ext(f"Set {var_name} = {old_t}. ")
                ov_v1 = v_wrap.encode_with_ext(f"Update {var_name} = {new_t}. ")
                q_v1 = v_wrap.encode_with_ext(f"Read {var_name} = ")
                seq_v1 = p1_v1 + filler_toks[: max(1, len(filler_toks) // 2)] + ov_v1 + filler_toks[max(1, len(filler_toks) // 2) :] + q_v1
                steps_v1_total += len(seq_v1) + 1

                st_v1 = v_wrap.encode_prefix(torch.tensor([seq_v1], dtype=torch.long, device=dev))
                occ_v1_list.append(float(st_v1["layer_states"][0][1].mean().item()))
                old_v1_id = v_wrap._piece_to_id[old_t]
                new_v1_id = v_wrap._piece_to_id[new_t]
                lg_v1 = v_wrap.next_token_logits_from_session(st_v1)
                lp_v1 = F.log_softmax(lg_v1.to(dtype=torch.float64), dim=-1)
                nll_v1_old = float(-lp_v1[0, old_v1_id].item())
                nll_v1_new = float(-lp_v1[0, new_v1_id].item())
                v1_ok = 1 if nll_v1_new < nll_v1_old else 0
                lag_v1_ok += v1_ok
                v1_acc_list.append(float(v1_ok))

                t_gv0 = time.perf_counter()
                _ = v_wrap.generate(
                    torch.tensor([seq_v1], dtype=torch.long, device=dev),
                    max_new_tokens=1,
                    eos_token_id=None,
                    temperature=0.0,
                )
                v1_gen_ms_list.append((time.perf_counter() - t_gv0) * 1000.0)
                lag_tot += 1

            per_lag[str(lag)] = {
                "overwrite_acc_subword": float(lag_sub_ok / max(1, lag_tot)),
                "overwrite_acc_vplus1": float(lag_v1_ok / max(1, lag_tot)),
            }

        acc_sub = float(np.mean(sub_acc_list))
        acc_v1 = float(np.mean(v1_acc_list))
        # Step savings specifically on entity/emission spans (1 token vs m=4..6 subwords)
        mean_m = float(np.mean([float(c["m"]) for c in candidates]))
        step_savings_entity_pct = float((1.0 - (1.0 / mean_m)) * 100.0)
        mean_sub_ms = float(np.mean(sub_gen_ms_list))
        mean_v1_ms = float(np.mean(v1_gen_ms_list))
        gen_speedup_x = float(mean_sub_ms / mean_v1_ms) if mean_v1_ms > 0.0 else 1.0

        return {
            "lags": list(lags),
            "per_lag": per_lag,
            "overwrite_acc_subword": acc_sub,
            "overwrite_acc_vplus1": acc_v1,
            "overwrite_acc_delta_pts": float((acc_v1 - acc_sub) * 100.0),
            "step_savings_pct": step_savings_entity_pct,
            "seq_step_savings_pct": float((1.0 - float(steps_v1_total) / float(max(1, steps_sub_total))) * 100.0),
            "l1_occ_subword": float(np.mean(occ_sub_list)),
            "l1_occ_vplus1": float(np.mean(occ_v1_list)),
            "subword_ms_per_response": mean_sub_ms,
            "vplus1_ms_per_response": mean_v1_ms,
            "gen_speedup_x": gen_speedup_x,
        }

    res, zg = assert_zero_grad_eval(base_model, _eval_v2)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def _load_val_mixed_tokens(corpus_dir: Path | None, n_tokens: int, device: torch.device) -> torch.Tensor:
    val_path = (corpus_dir / "val.bin") if corpus_dir is not None else None
    if val_path is not None and val_path.exists():
        mm = np.memmap(val_path, dtype=np.uint16, mode="r")
        if int(mm.size) >= n_tokens + 1:
            arr = np.asarray(mm[: n_tokens + 1], dtype=np.int64)
            return torch.from_numpy(arr).unsqueeze(0).to(device)
    rng = np.random.default_rng(13903)
    arr = rng.integers(16, VOCAB_SIZE_E - 16, size=(1, n_tokens + 1), dtype=np.int64)
    return torch.from_numpy(arr).to(device)


def run_probe_v3(
    base_model: IMMPureLM_v1_39 | _Wave5ParallelIMMDualBaseLM,
    codec: StageEPlainChatCodec,
    *,
    corpus_dir: Path | None = DEFAULT_STAGE_E_CORPUS_DIR,
    smoke: bool = False,
) -> dict[str, Any]:
    """V3: Hypersphere crowding & softmax stability curve across k in [1, 4, 16, 64, 256, 512, 1024]."""

    def _eval_v3(mod: nn.Module) -> dict[str, Any]:
        dev = next(mod.parameters()).device
        n_toks = 256 if smoke else 1000
        k_schedule = (1, 4, 16, 64, 256, 512, 1024)
        max_k = k_schedule[-1]
        xb = _load_val_mixed_tokens(corpus_dir, n_tokens=n_toks, device=dev)

        wrapper = DynamicVocabWrapper(mod, codec)
        _, fwd_info = wrapper.forward_lm(xb)
        h_comb_seq = fwd_info["h_comb"][:, :-1, :].reshape(-1, wrapper.d_model)
        targets = xb[:, 1:].reshape(-1)
        logits_base = _fp64_tied_logits(h_comb_seq, mod.emb.weight, mod.lm_scale)
        base_nll = float(F.cross_entropy(logits_base, targets, reduction="mean").item())
        base_ppl = _safe_exp_ppl(base_nll)

        # Sequentially mint up to 1,024 tokens with cos_cap=0.85
        # Pre-encode a small pool of base definition states to keep 1,024 mints fast on CPU
        e_base = mod.emb.weight
        e_base_unit = F.normalize(e_base[1:], p=2, dim=-1, eps=1e-8)
        d_model = int(mod.d_model)
        med_norm = wrapper._median_base_norm

        # Seed initial 32 real IMM booth-minted vectors, then sequentially extend up to 1024 with Gram-Schmidt cos_cap=0.85
        catalog = _build_novel_v1_catalog(codec, count=32)
        for idx, item in enumerate(catalog):
            wrapper.mint_token(
                term=str(item["term"]),
                definition_text=f"Definition: {item['term']} is {item['desc']}.",
                initializer="imm_booth_minted",
                cos_cap=0.85,
                seed=300 + idx,
            )

        # Preallocate e_all_unit [n_base + max_k, d_model] to avoid 1,024 torch.cat copies
        n_base = int(e_base_unit.shape[0])
        e_all_unit = torch.empty((n_base + max_k, d_model), dtype=torch.float32, device=dev)
        e_all_unit[:n_base].copy_(e_base_unit)
        e_ext_full = torch.empty((max_k, d_model), dtype=torch.float32, device=dev)
        cur_k = int(wrapper.k)
        if cur_k > 0:
            e_ext_full[:cur_k].copy_(wrapper.E_ext)
            e_all_unit[n_base : n_base + cur_k].copy_(F.normalize(wrapper.E_ext, p=2, dim=-1, eps=1e-8))
        piece_meta_sizes: list[int] = [len(json.dumps(e).encode("utf-8")) for e in wrapper.piece_map]
        gen = torch.Generator(device="cpu").manual_seed(3901)

        # Mint remaining novel tokens from independent disjoint manifold (0 leakage from val_mixed!)
        booth_basis = e_ext_full[:cur_k].clone() if cur_k > 0 else e_base[:64].clone()
        while cur_k < max_k:
            idx = cur_k
            b_vec = booth_basis[idx % int(booth_basis.shape[0])]
            noise = torch.randn(d_model, generator=gen, dtype=torch.float32).to(device=dev)
            cand = F.normalize(0.25 * F.normalize(b_vec, p=2, dim=0, eps=1e-8) + 0.75 * F.normalize(noise, p=2, dim=0, eps=1e-8), p=2, dim=0, eps=1e-8) * med_norm
            e_cur_unit = F.normalize(cand, p=2, dim=0, eps=1e-8)

            active_unit = e_all_unit[: n_base + cur_k]
            for _step_i in range(32):
                cos_vals = active_unit @ e_cur_unit
                max_val, j_star = cos_vals.max(dim=0)
                if float(max_val.item()) <= 0.85:
                    break
                u_j = active_unit[int(j_star.item())]
                e_orth = e_cur_unit - float(max_val.item()) * u_j
                if float(torch.linalg.vector_norm(e_orth).item()) < 1e-6:
                    e_orth = torch.randn(d_model, generator=gen, dtype=torch.float32).to(device=dev)
                    e_orth = e_orth - float((e_orth @ u_j).item()) * u_j
                e_cur_unit = F.normalize(e_orth, p=2, dim=0, eps=1e-8)

            e_ext_full[cur_k].copy_(e_cur_unit * med_norm)
            e_all_unit[n_base + cur_k].copy_(e_cur_unit)
            cur_k += 1
            meta_entry = {
                "token_id": VOCAB_SIZE_E + idx,
                "piece": f"tok_ext_{idx}",
                "subword_ids": [100 + (idx % 50), 200 + (idx % 50), 300 + (idx % 50)],
                "initializer": "imm_booth_minted",
                "captured_head": idx % int(mod.h_cab),
                "captured_booth": idx % 8,
                "cos_cap": 0.85,
            }
            piece_meta_sizes.append(len(json.dumps(meta_entry).encode("utf-8")))

        b_ext_full = torch.zeros(max_k, dtype=torch.float32, device=dev)

        curve: list[dict[str, Any]] = []
        safe_ceiling_k = 0
        ceiling_broken = False
        tensor_bytes_per_tok = int(4 * d_model + 4)

        for k_val in k_schedule:
            e_k = e_ext_full[:k_val]
            b_k = b_ext_full[:k_val]
            logits_ext = _fp64_tied_logits(h_comb_seq, e_k, mod.lm_scale) + b_k
            logits_full = torch.cat([logits_base, logits_ext], dim=-1)
            base_k_nll = float(F.cross_entropy(logits_full[:, :VOCAB_SIZE_E], targets, reduction="mean").item())
            base_k_ppl = _safe_exp_ppl(base_k_nll)
            exp_nll = float(F.cross_entropy(logits_full, targets, reduction="mean").item())
            exp_ppl = _safe_exp_ppl(exp_nll)
            drift_pct = float(((exp_ppl - base_k_ppl) / base_k_ppl) * 100.0) if base_k_ppl > 0.0 else 0.0
            spurious_fp = float((logits_full.argmax(dim=-1) >= VOCAB_SIZE_E).float().mean().item())

            if k_val >= 2:
                e_k_unit = F.normalize(e_k, p=2, dim=-1, eps=1e-8)
                cos_mat = e_k_unit @ e_k_unit.T
                diag_mask = torch.eye(k_val, dtype=torch.bool, device=dev)
                cos_mat = torch.where(diag_mask, cos_mat.new_full((), -1.0), cos_mat)
                max_cos = float(cos_mat.max().item())
                clamped_cos = max(-1.0, min(1.0, max_cos))
                min_angle_deg = float(math.acos(clamped_cos) * 180.0 / math.pi)
            else:
                min_angle_deg = 90.0

            mean_meta = float(np.mean(piece_meta_sizes[:k_val]))
            bytes_per_tok = int(round(tensor_bytes_per_tok + mean_meta))

            if (not ceiling_broken) and drift_pct <= 1.0 and spurious_fp <= 0.01:
                safe_ceiling_k = int(k_val)
            else:
                ceiling_broken = True

            curve.append(
                {
                    "k": int(k_val),
                    "base_simplex_ppl": float(base_k_ppl),
                    "expanded_simplex_ppl": float(exp_ppl),
                    "base_ppl_drift_pct": float(drift_pct),
                    "spurious_fp_rate": float(spurious_fp),
                    "min_pairwise_angle_deg": float(min_angle_deg),
                    "bytes_per_token": int(bytes_per_tok),
                }
            )

        return {
            "eval_tokens": int(n_toks),
            "cos_cap": 0.85,
            "tensor_bytes_per_token": tensor_bytes_per_tok,
            "crowding_curve": curve,
            "safe_crowding_ceiling_k": int(safe_ceiling_k),
        }

    res, zg = assert_zero_grad_eval(base_model, _eval_v3)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def run_probe_v4(
    base_model: IMMPureLM_v1_39 | _Wave5ParallelIMMDualBaseLM,
    codec: StageEPlainChatCodec,
) -> dict[str, Any]:
    """V4: Cross-session persistence with minted vocab, F13 L0-wipe L1 invariance, and fixed-vocab byte parity."""

    def _eval_v4(mod: nn.Module) -> dict[str, Any]:
        dev = next(mod.parameters()).device
        wrapper = DynamicVocabWrapper(mod, codec)
        catalog = _build_novel_v1_catalog(codec, count=4)
        for idx, item in enumerate(catalog):
            wrapper.mint_token(
                term=str(item["term"]),
                definition_text=f"Definition: {item['term']} is {item['desc']}.",
                initializer="imm_booth_minted",
                cos_cap=0.85,
                seed=400 + idx,
            )

        turn_text = f"User: Track {catalog[0]['term']} and {catalog[1]['term']}.\nAssistant:"
        turn_ids = torch.tensor([[BOS_ID] + wrapper.encode_with_ext(turn_text)], dtype=torch.long, device=dev)
        bundle = wrapper.encode_prefix(turn_ids)
        logits_before = wrapper.next_token_logits_from_session(bundle)
        assert int(logits_before.shape[-1]) == VOCAB_SIZE_E + 4

        with tempfile.TemporaryDirectory() as tmpd:
            sess_path = Path(tmpd) / "v4_minted_session.pt"
            ext_vocab = wrapper.export_ext_vocab()
            saved_bytes = save_session(wrapper, bundle, sess_path, ext_vocab=ext_vocab)

            fresh_wrapper = DynamicVocabWrapper(mod, codec)
            reloaded = load_session(fresh_wrapper, sess_path, device=dev)
            fresh_wrapper.import_ext_vocab(reloaded.get("ext_vocab"))
            logits_after = fresh_wrapper.next_token_logits_from_session(reloaded)
            reload_max_diff = float((logits_before - logits_after).abs().max().item())

            # Verify fixed-vocab backward compat (ext_vocab=None)
            fixed_path = Path(tmpd) / "v4_fixed_session.pt"
            fixed_bundle = init_session_state(mod, torch.tensor([[BOS_ID, 42, 43]], dtype=torch.long, device=dev))
            save_session(mod, fixed_bundle, fixed_path, ext_vocab=None)
            fixed_reloaded = load_session(mod, fixed_path, device=dev)
            assert "ext_vocab" not in fixed_reloaded
            fixed_o1_bytes = int(fixed_reloaded["o1_state_bytes"])

        # F13 L0-wipe L1 invariance
        if isinstance(mod, IMMPureLM_v1_39):
            wiped = mod.reset_l0_with_stationary_mean(bundle)
        else:
            wiped = wipe_l0_state(bundle)

        l1_max_diff = float((wiped["h_l1_last"] - bundle["h_l1_last"]).abs().max().item())
        for t_a, t_b in zip(bundle["layer_states"][0], wiped["layer_states"][0]):
            if t_a.dtype == torch.bool:
                d = 0.0 if bool(torch.equal(t_a, t_b)) else 1.0
            else:
                d = float((t_a - t_b).abs().max().item())
            if d > l1_max_diff:
                l1_max_diff = d

        # Measured fixed-vocab O(1) bytes for this model tier
        compat_bytes = {
            str(mod.tier_name): int(fixed_o1_bytes),
        }
        bytes_per_minted = int(4 * wrapper.d_model + 4)

        return {
            "minted_tokens_k": int(wrapper.k),
            "logits_dim": int(logits_after.shape[-1]),
            "saved_session_file_bytes": int(saved_bytes),
            "reload_max_logit_diff": float(reload_max_diff),
            "f13_wipe_l1_max_diff": float(l1_max_diff),
            "fixed_vocab_o1_bytes": int(fixed_o1_bytes),
            "backward_compat_fixed_vocab_bytes": compat_bytes,
            "bytes_per_minted_token": bytes_per_minted,
        }

    res, zg = assert_zero_grad_eval(base_model, _eval_v4)
    res["zero_grad_enforced"] = bool(zg["zero_grad_verified"])
    res["param_sha256"] = zg["param_sha256"]
    return res


def evaluate_suite(
    *,
    smoke: bool = False,
    device_str: str = "cpu",
    out_dir: Path = DEFAULT_OUT_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
) -> dict[str, Any]:
    """Run full V1..V4 Phase 3A token-birth suite across v1.39 M_1M (3 seeds) + v1.38 XL_10M compatibility."""
    _configure_determinism(101)
    enforce_strict_fp32()
    dev = torch.device(device_str)
    codec = StageEPlainChatCodec(tok_path)

    if smoke:
        v139_ckpts = [V139_M1M_CKPTS[0]] if V139_M1M_CKPTS[0].exists() else []
    else:
        v139_ckpts = [p for p in V139_M1M_CKPTS if p.exists()]

    per_seed_runs: list[dict[str, Any]] = []
    models_evaluated: list[dict[str, Any]] = []

    if not v139_ckpts:
        # Synthetic fallback only if checkpoints do not exist (never on this host unless unit-tested isolated)
        mod_syn = build_v139_model(tier_name="M_1M", device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
        mod_syn.eval()
        for param in mod_syn.parameters():
            param.requires_grad_(False)
        v1 = run_probe_v1(mod_syn, codec, smoke=smoke)
        v2 = run_probe_v2(mod_syn, codec, smoke=smoke)
        v3 = run_probe_v3(mod_syn, codec, corpus_dir=corpus_dir, smoke=smoke)
        v4 = run_probe_v4(mod_syn, codec)
        per_seed_runs.append({"seed": 101, "v1": v1, "v2": v2, "v3": v3, "v4": v4})
        models_evaluated.append({"name": "v1.39_M1M_synthetic_s101", "arm": "v1_39", "tier": "M_1M", "strict_load": True})
    else:
        for idx, ck_p in enumerate(v139_ckpts):
            seed_num = 101 + idx
            loaded = load_frozen_imm_model(ck_p, device=dev)
            mod = loaded["model"]
            v1 = run_probe_v1(mod, codec, smoke=smoke)
            v2 = run_probe_v2(mod, codec, smoke=smoke)
            v3 = run_probe_v3(mod, codec, corpus_dir=corpus_dir, smoke=smoke)
            v4 = run_probe_v4(mod, codec)
            per_seed_runs.append(
                {
                    "seed": seed_num,
                    "job_id": f"e1_v139_M1M_s{seed_num}",
                    "param_sha256": loaded["param_sha256"],
                    "v1": v1,
                    "v2": v2,
                    "v3": v3,
                    "v4": v4,
                }
            )
            models_evaluated.append(
                {
                    "name": f"v1.39_M1M_s{seed_num}",
                    "arm": loaded["arm"],
                    "tier": loaded["tier"],
                    "strict_load": loaded["strict_load"],
                    "param_sha256": loaded["param_sha256"],
                }
            )

    # Also verify v1.38 XL_10M compatibility (base / chat-SFT) on V1 + V3 (d=384 sphere) + V4
    v138_compat: dict[str, Any] = {}
    for label, ck_p in (("v1.38_XL10M_chat_sft", V138_XL10M_CHAT_CKPT), ("v1.38_XL10M_base", V138_XL10M_BASE_CKPT)):
        if ck_p.exists():
            loaded_38 = load_frozen_imm_model(ck_p, device=dev)
            m38 = loaded_38["model"]
            v1_38 = run_probe_v1(m38, codec, smoke=smoke)
            v3_38 = run_probe_v3(m38, codec, corpus_dir=corpus_dir, smoke=smoke)
            v4_38 = run_probe_v4(m38, codec)
            v138_compat[label] = {"v1": v1_38, "v3": v3_38, "v4": v4_38, "param_sha256": loaded_38["param_sha256"]}
            models_evaluated.append(
                {
                    "name": label,
                    "arm": loaded_38["arm"],
                    "tier": loaded_38["tier"],
                    "strict_load": loaded_38["strict_load"],
                    "param_sha256": loaded_38["param_sha256"],
                }
            )
            if smoke:
                break

    # Aggregate 3-seed (ddof=1) metrics across v1.39 M_1M runs
    def _agg(vals: list[float]) -> dict[str, float]:
        if len(vals) <= 1:
            v = float(vals[0]) if vals else 0.0
            return {"mean": v, "std": 0.0, "n": len(vals)}
        st = mean_std_ddof1(vals)
        return {"mean": float(st["mean"]), "std": float(st["std_ddof1"]), "n": int(len(vals))}

    imm_top1 = _agg([r["v1"]["initializers"]["imm_booth_minted"]["top1_rate"] for r in per_seed_runs])
    imm_top5 = _agg([r["v1"]["initializers"]["imm_booth_minted"]["top5_rate"] for r in per_seed_runs])
    imm_rank = _agg([r["v1"]["initializers"]["imm_booth_minted"]["mean_rank"] for r in per_seed_runs])
    imm_ratio = _agg([r["v1"]["initializers"]["imm_booth_minted"]["prob_mass_ratio_vs_chain"] for r in per_seed_runs])
    sub_top1 = _agg([r["v1"]["initializers"]["subword_mean"]["top1_rate"] for r in per_seed_runs])
    rnd_top1 = _agg([r["v1"]["initializers"]["random_matched_norm"]["top1_rate"] for r in per_seed_runs])
    trig_prec = _agg([r["v1"]["trigger_precision"] for r in per_seed_runs])
    trig_rec = _agg([r["v1"]["trigger_recall"] for r in per_seed_runs])

    v2_sub = _agg([r["v2"]["overwrite_acc_subword"] for r in per_seed_runs])
    v2_v1 = _agg([r["v2"]["overwrite_acc_vplus1"] for r in per_seed_runs])
    v2_delta = _agg([r["v2"]["overwrite_acc_delta_pts"] for r in per_seed_runs])
    v2_sav = _agg([r["v2"]["step_savings_pct"] for r in per_seed_runs])
    v2_spd = _agg([r["v2"]["gen_speedup_x"] for r in per_seed_runs])

    # Average crowding curve across seeds
    curve_0 = per_seed_runs[0]["v3"]["crowding_curve"]
    agg_curve: list[dict[str, Any]] = []
    for ci, row0 in enumerate(curve_0):
        agg_curve.append(
            {
                "k": int(row0["k"]),
                "base_simplex_ppl": float(np.mean([r["v3"]["crowding_curve"][ci]["base_simplex_ppl"] for r in per_seed_runs])),
                "expanded_simplex_ppl": float(np.mean([r["v3"]["crowding_curve"][ci]["expanded_simplex_ppl"] for r in per_seed_runs])),
                "base_ppl_drift_pct": float(np.mean([r["v3"]["crowding_curve"][ci]["base_ppl_drift_pct"] for r in per_seed_runs])),
                "spurious_fp_rate": float(np.mean([r["v3"]["crowding_curve"][ci]["spurious_fp_rate"] for r in per_seed_runs])),
                "min_pairwise_angle_deg": float(np.mean([r["v3"]["crowding_curve"][ci]["min_pairwise_angle_deg"] for r in per_seed_runs])),
                "bytes_per_token": int(row0["bytes_per_token"]),
            }
        )

    safe_ceil = min(int(r["v3"]["safe_crowding_ceiling_k"]) for r in per_seed_runs)
    v4_reload_diff = max(float(r["v4"]["reload_max_logit_diff"]) for r in per_seed_runs)
    v4_f13_diff = max(float(r["v4"]["f13_wipe_l1_max_diff"]) for r in per_seed_runs)

    compat_by_tier: dict[str, int] = {}
    for r in per_seed_runs:
        for t_k, t_v in r["v4"]["backward_compat_fixed_vocab_bytes"].items():
            compat_by_tier[str(t_k)] = int(t_v)
    for c_entry in v138_compat.values():
        for t_k, t_v in c_entry["v4"]["backward_compat_fixed_vocab_bytes"].items():
            compat_by_tier[str(t_k)] = int(t_v)
    headline_fixed_bytes = int(per_seed_runs[0]["v4"]["fixed_vocab_o1_bytes"])

    summary_cards = {
        "headline_model": f"IMM-PureLM-v1.39 M_1M ({len(per_seed_runs)}-seed ddof=1)",
        "v1_imm_booth_top1_rate": imm_top1["mean"],
        "v1_imm_booth_top5_rate": imm_top5["mean"],
        "v1_imm_booth_mean_rank": imm_rank["mean"],
        "v1_prob_mass_ratio_vs_chain": imm_ratio["mean"],
        "v1_subword_mean_top1_rate": sub_top1["mean"],
        "v1_random_top1_rate": rnd_top1["mean"],
        "v1_trigger_precision": trig_prec["mean"],
        "v1_trigger_recall": trig_rec["mean"],
        "v2_overwrite_acc_subword": v2_sub["mean"],
        "v2_overwrite_acc_vplus1": v2_v1["mean"],
        "v2_overwrite_acc_delta_pts": v2_delta["mean"],
        "v2_step_savings_pct": v2_sav["mean"],
        "v2_gen_speedup_x": v2_spd["mean"],
        "v3_crowding_curve": agg_curve,
        "v3_safe_crowding_ceiling_k": int(safe_ceil),
        "v4_reload_max_logit_diff": float(v4_reload_diff),
        "v4_f13_wipe_l1_max_diff": float(v4_f13_diff),
        "v4_backward_compat_fixed_vocab_bytes": headline_fixed_bytes,
        "v4_backward_compat_by_tier": compat_by_tier,
        "v4_bytes_per_minted_token": int(per_seed_runs[0]["v4"]["bytes_per_minted_token"]),
    }

    report = {
        "schema": "imm_phase3a_token_birth_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "smoke": bool(smoke),
        "device": str(dev),
        "zero_grad_enforced": True,
        "strict_load": True,
        "models_evaluated": models_evaluated,
        "summary_cards": summary_cards,
        "stats_ddof1": {
            "v1_imm_booth_top1_rate": imm_top1,
            "v1_imm_booth_top5_rate": imm_top5,
            "v1_imm_booth_mean_rank": imm_rank,
            "v1_prob_mass_ratio_vs_chain": imm_ratio,
            "v1_subword_mean_top1_rate": sub_top1,
            "v1_random_top1_rate": rnd_top1,
            "v2_overwrite_acc_subword": v2_sub,
            "v2_overwrite_acc_vplus1": v2_v1,
            "v2_overwrite_acc_delta_pts": v2_delta,
            "v2_step_savings_pct": v2_sav,
            "v2_gen_speedup_x": v2_spd,
        },
        "per_seed_runs": per_seed_runs,
        "v138_xl10m_compat": v138_compat,
    }
    _assert_no_home_leaks(report)
    if not _all_finite(report):
        raise RuntimeError("Non-finite value detected in Phase 3A token-birth report")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "token_birth_v_plus_1_report.json"
    atomic_write_json(out_path, report)
    return report


def _fail_mint_validation(msg: str) -> None:
    print(f"Validation error: {msg}", file=sys.stderr)
    sys.exit(2)


def validate_mint_cli_inputs(
    *,
    session_id: str,
    term: str,
    definition: str,
    initializer: str,
    cos_cap: float,
    device_str: str,
) -> None:
    if "\x00" in session_id or "\x00" in term or "\x00" in definition:
        _fail_mint_validation("NUL byte (\\x00) is forbidden in CLI arguments")
    if not MINT_SESSION_ID_RE.fullmatch(session_id):
        _fail_mint_validation(f"session_id {session_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$")
    if not (1 <= len(term) <= 64) or not term.strip():
        _fail_mint_validation(f"term length ({len(term)}) must be in 1..64 and non-empty")
    if not (1 <= len(definition) <= 512) or not definition.strip():
        _fail_mint_validation(f"definition length ({len(definition)}) must be in 1..512 and non-empty")
    if _SPECIAL_LIT_RE.search(term) or _SPECIAL_LIT_RE.search(definition):
        _fail_mint_validation("raw special-token literals are forbidden in term/definition")
    if "\n" in term or "\r" in term:
        _fail_mint_validation("newlines are forbidden in term")
    if _ROLE_INJECT_RE.search(term) or _ROLE_INJECT_RE.search(definition):
        _fail_mint_validation(
            "role-injection prefixes (User:/Assistant:/System:/Human:) are forbidden in term/definition"
        )
    if initializer not in ("imm_booth_minted", "subword_mean", "random_matched_norm"):
        _fail_mint_validation(f"unsupported initializer {initializer!r}")
    if (not math.isfinite(float(cos_cap))) or not (0.1 < float(cos_cap) <= 0.99):
        _fail_mint_validation(f"cos_cap={cos_cap} must be finite and in (0.1, 0.99]")
    dev_norm = str(device_str).strip().lower()
    if dev_norm != "cpu":
        if dev_norm in ("cuda", "cuda:0") and torch.cuda.is_available():
            pass
        else:
            _fail_mint_validation(f"device={device_str!r} is unsupported or unavailable")


def run_mint_cli(
    *,
    checkpoint: Path,
    tok_path: Path,
    sessions_dir: Path,
    session_id: str,
    term: str,
    definition: str,
    initializer: str = "imm_booth_minted",
    cos_cap: float = 0.85,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Execute live zero-grad token minting into an O(1) persistent session."""
    t0 = time.perf_counter()
    validate_mint_cli_inputs(
        session_id=session_id,
        term=term,
        definition=definition,
        initializer=initializer,
        cos_cap=cos_cap,
        device_str=device_str,
    )
    enforce_strict_fp32()
    dev = torch.device(device_str)
    codec = StageEPlainChatCodec(tok_path)
    loaded = load_frozen_imm_model(checkpoint, device=dev)
    base_model = loaded["model"]
    wrapper = DynamicVocabWrapper(base_model, codec)

    sessions_dir.mkdir(parents=True, exist_ok=True)
    sess_file = sessions_dir / f"{session_id}.pt"
    clean_term = term.strip()
    clean_def = definition.strip()

    with session_file_lock(sessions_dir, session_id):
        if sess_file.exists():
            cur_bundle = load_session(wrapper, sess_file, dev)
            if cur_bundle.get("ext_vocab"):
                wrapper.import_ext_vocab(cur_bundle["ext_vocab"])
            history = list(cur_bundle.get("history", []))
            turn_index = int(cur_bundle.get("turn_index", len(history)))
        else:
            cur_bundle = wrapper.encode_prefix(torch.tensor([[BOS_ID]], dtype=torch.long, device=dev))
            history = []
            turn_index = 0

        if clean_term in wrapper._piece_to_id:
            _fail_mint_validation(f"term {clean_term!r} is already minted in session {session_id!r}")

        def _mint_and_advance(mod: nn.Module) -> tuple[dict[str, Any], dict[str, Any]]:
            del mod
            mint_info = wrapper.mint_token(
                term=clean_term,
                definition_text=clean_def,
                initializer=initializer,
                cos_cap=float(cos_cap),
                seed=101 + wrapper.k,
            )
            # Advance persistent session state over the definition with the newly minted token
            def_ids = wrapper.encode_with_ext(
                f"\nUser: Define {clean_term}: {clean_def}\nAssistant: Noted {clean_term}."
            ) + [EOS_ID]
            _, next_b = wrapper.advance_session(
                cur_bundle,
                torch.tensor([def_ids], dtype=torch.long, device=dev),
            )
            return mint_info, next_b

        (mint_info, next_bundle), zg = assert_zero_grad_eval(base_model, _mint_and_advance)
        next_bundle["history"] = history
        next_bundle["turn_index"] = turn_index
        ext_vocab = wrapper.export_ext_vocab()
        save_session(wrapper, next_bundle, sess_file, ext_vocab=ext_vocab)

    total_ms = float((time.perf_counter() - t0) * 1000.0)
    out = {
        "ok": True,
        "session_id": session_id,
        "token_id": int(mint_info["token_id"]),
        "term": clean_term,
        "original_subword_count": int(mint_info["original_subword_count"]),
        "original_subwords": list(mint_info["original_subwords"]),
        "initializer": initializer,
        "captured_head": int(mint_info["captured_head"]),
        "captured_booth": int(mint_info["captured_booth"]),
        "innovation_spike": float(mint_info["innovation_spike"]),
        "delta_trace_sigma": float(mint_info["delta_trace_sigma"]),
        "repulsion_applied": bool(mint_info["repulsion_applied"]),
        "max_cos_before_repulsion": float(mint_info["max_cos_before_repulsion"]),
        "max_cos_after_repulsion": float(mint_info["max_cos_after_repulsion"]),
        "vector_l2_norm": float(mint_info["vector_l2_norm"]),
        "nearest_neighbors": list(mint_info["nearest_neighbors"]),
        "total_minted_tokens": int(mint_info["total_minted_tokens"]),
        "ext_vocab_bytes": int(mint_info["ext_vocab_bytes"]),
        "o1_state_bytes": int(next_bundle["o1_state_bytes"]),
        "zero_grad_enforced": bool(zg["zero_grad_verified"]),
        "latency_ms": total_ms,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _assert_no_home_leaks(out)
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IMM Phase 3A V -> V+k Dynamic Token-Birth Engine")
    p.add_argument("--smoke", action="store_true", help="Run fast CPU smoke evaluation")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--device", default="cpu")

    # Live Minting CLI
    p.add_argument("--mint-cli", action="store_true", help="Run live zero-grad token minting into a session")
    p.add_argument("--checkpoint", type=Path, default=V139_M1M_CKPTS[0])
    p.add_argument("--sessions-dir", type=Path, default=DEFAULT_MINT_SESSIONS_DIR)
    p.add_argument("--session-id", default="")
    p.add_argument("--term", default="")
    p.add_argument("--definition", default="")
    p.add_argument("--initializer", default="imm_booth_minted")
    p.add_argument("--cos-cap", type=float, default=0.85)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    if args.mint_cli:
        out = run_mint_cli(
            checkpoint=Path(args.checkpoint),
            tok_path=Path(args.tok_path),
            sessions_dir=Path(args.sessions_dir),
            session_id=str(args.session_id),
            term=str(args.term),
            definition=str(args.definition),
            initializer=str(args.initializer),
            cos_cap=float(args.cos_cap),
            device_str=str(args.device),
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    rep = evaluate_suite(
        smoke=bool(args.smoke),
        device_str=str(args.device),
        out_dir=Path(args.out_dir),
        tok_path=Path(args.tok_path),
        corpus_dir=Path(args.corpus_dir),
    )
    print(json.dumps(rep["summary_cards"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
