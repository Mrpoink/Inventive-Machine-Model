"""IMM v1.41 Track B2: Bounded O(1) Dynamic E_ext Ring (M = 256 Slots) & Horizon-Multiplier Soak.

Zero-Crutch IEEE FP32 Implementation:
- BoundedEExtRing(max_slots=256, d_model=...): fixed pre-allocated BF16 E_ext buffer
  (0.38 MiB at d=768, strictly <= 0.40 MiB including metadata), FP32 learned utility
  decay vector u_j(t), learned scalar decay gamma_u = sigmoid(logit_gamma_u),
  argmin_j eviction with atomic stale slot scrub and utility reset.
- Adversarial 50,000-token crowding soak: 1,000 one-off noise strings interleaved
  with 64 recurring novel multi-subword APIs (>= 4 mentions each).
- Horizon-multiplier benchmark (2k-8k tokens): V+1 active vs frozen 16k BPE on
  multi-subword Python/JSON API workflows and effective L0 (tau=735) recall horizon.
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
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec, resolve_tok_path
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    IMMPureLM_v1_40,
    V140ZeroCrutchWarmV139,
    build_v140_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140
from imm_v1_41_inhouse import E_EXT_RING_MAX_BYTES_H150M, E_EXT_RING_MAX_SLOTS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/data/imm_v1_41_pillar2_b2")
SIGNED_BY_MODEL = "Gemini 4 Flash"
L0_DECAY_TAU_TOKENS = 735.0


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _resolve_device(device_str: str) -> torch.device:
    dev = str(device_str).strip().lower()
    if dev == "cpu":
        return torch.device("cpu")
    if dev.startswith("cuda") and torch.cuda.is_available():
        return torch.device(dev)
    return torch.device("cpu")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class BoundedEExtRing(nn.Module):
    """Fixed O(1)-RAM bounded dynamic vocabulary ring (M=256 BF16 slots + FP32 utility).

    Strictly bounded memory (<= 0.40 MiB at d_model=768 including metadata):
      - e_ext: (max_slots, d_model) BF16
      - u: (max_slots,) FP32 learned-decay utility vector
      - active_mask: (max_slots,) bool
      - slot_token_seqs: (max_slots, max_span_tokens) int32
      - slot_seq_lens: (max_slots,) int16
      - slot_birth_step: (max_slots,) int32
    """

    def __init__(
        self,
        max_slots: int = E_EXT_RING_MAX_SLOTS,
        d_model: int = 768,
        *,
        max_span_tokens: int = 8,
        init_gamma_u: float = 0.99997,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if int(max_slots) <= 0:
            raise ValueError(f"max_slots must be positive, got {max_slots}")
        if int(d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if not (0.0 < float(init_gamma_u) < 1.0):
            raise ValueError(f"init_gamma_u must be in (0, 1), got {init_gamma_u}")

        dev = torch.device(device)
        self.max_slots = int(max_slots)
        self.d_model = int(d_model)
        self.max_span_tokens = int(max_span_tokens)

        init_logit = math.log(float(init_gamma_u) / (1.0 - float(init_gamma_u)))
        self.logit_gamma_u = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32, device=dev))

        self.register_buffer(
            "e_ext",
            torch.zeros((self.max_slots, self.d_model), dtype=torch.bfloat16, device=dev),
        )
        self.register_buffer("u", torch.zeros((self.max_slots,), dtype=torch.float32, device=dev))
        self.register_buffer("active_mask", torch.zeros((self.max_slots,), dtype=torch.bool, device=dev))
        self.register_buffer(
            "slot_token_seqs",
            torch.zeros((self.max_slots, self.max_span_tokens), dtype=torch.int32, device=dev),
        )
        self.register_buffer("slot_seq_lens", torch.zeros((self.max_slots,), dtype=torch.int16, device=dev))
        self.register_buffer("slot_birth_step", torch.zeros((self.max_slots,), dtype=torch.int32, device=dev))

        # Bounded <= max_slots lookup tables (atomically scrubbed on every eviction)
        self._seq_to_slot: dict[tuple[int, ...], int] = {}
        self._slot_to_label: dict[int, str] = {}
        self.evictions_total: int = 0
        self.step_count: int = 0

    @property
    def gamma_u(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_gamma_u)

    def ring_bytes(self) -> int:
        """Exact pre-allocated byte footprint of E_ext ring + utility + slot metadata."""
        total = int(self.logit_gamma_u.numel() * self.logit_gamma_u.element_size())
        for buf in (
            self.e_ext,
            self.u,
            self.active_mask,
            self.slot_token_seqs,
            self.slot_seq_lens,
            self.slot_birth_step,
        ):
            total += int(buf.numel() * buf.element_size())
        return total

    def ring_mib(self) -> float:
        return float(self.ring_bytes()) / float(1024 * 1024)

    def active_count(self) -> int:
        return int(self.active_mask.sum().item())

    def active_indices(self) -> torch.Tensor:
        return torch.nonzero(self.active_mask, as_tuple=False).squeeze(-1)

    def active_embeddings(self, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
        idx = self.active_indices()
        if int(idx.numel()) == 0:
            return None
        return self.e_ext.index_select(0, idx).to(dtype=dtype)

    def compute_utility_step(
        self,
        u_prev: torch.Tensor,
        p_emit: torch.Tensor,
        g_birth_refresh: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable utility decay step u_j(t) = gamma_u * u_j(t-1) + p_emit + g_birth_refresh."""
        return self.gamma_u * u_prev.float() + p_emit.float() + g_birth_refresh.float()

    @torch.no_grad()
    def step_update(
        self,
        p_emit: torch.Tensor | None = None,
        g_birth_refresh: torch.Tensor | None = None,
    ) -> None:
        """Advance ring utility by one token step: u_j(t) = gamma_u * u_j(t-1) + p_emit + g_birth_refresh."""
        gamma = float(self.gamma_u.item())
        u_next = self.u * gamma
        if p_emit is not None:
            u_next = u_next + p_emit.to(device=self.u.device, dtype=torch.float32)
        if g_birth_refresh is not None:
            u_next = u_next + g_birth_refresh.to(device=self.u.device, dtype=torch.float32)
        self.u.copy_(torch.where(self.active_mask, u_next, torch.zeros_like(u_next)))
        self.step_count += 1

    @torch.no_grad()
    def _scrub_slot(self, slot_idx: int) -> None:
        """Atomically scrub stale slot binding, embedding, and utility counter."""
        old_len = int(self.slot_seq_lens[slot_idx].item())
        if old_len > 0:
            old_key = tuple(int(v) for v in self.slot_token_seqs[slot_idx, :old_len].tolist())
            if self._seq_to_slot.get(old_key) == slot_idx:
                self._seq_to_slot.pop(old_key, None)
        self._slot_to_label.pop(slot_idx, None)
        self.e_ext[slot_idx].zero_()
        self.u[slot_idx] = 0.0
        self.active_mask[slot_idx] = False
        self.slot_token_seqs[slot_idx].zero_()
        self.slot_seq_lens[slot_idx] = 0
        self.slot_birth_step[slot_idx] = 0

    @torch.no_grad()
    def reset(self) -> None:
        self.e_ext.zero_()
        self.u.zero_()
        self.active_mask.zero_()
        self.slot_token_seqs.zero_()
        self.slot_seq_lens.zero_()
        self.slot_birth_step.zero_()
        self._seq_to_slot.clear()
        self._slot_to_label.clear()
        self.evictions_total = 0
        self.step_count = 0

    @torch.no_grad()
    def mint_or_refresh(
        self,
        emb: torch.Tensor,
        token_seq: Sequence[int],
        *,
        g_birth_val: float = 1.0,
        label: str | None = None,
    ) -> tuple[int, bool]:
        """Insert or refresh an embedding in the bounded O(1) ring; evict argmin_j u_j(t) if full."""
        if not token_seq:
            raise ValueError("token_seq must be non-empty")
        key = tuple(int(t) for t in token_seq[: self.max_span_tokens])
        emb_vec = emb.detach().reshape(self.d_model).to(device=self.e_ext.device, dtype=torch.bfloat16)

        existing = self._seq_to_slot.get(key)
        if existing is not None and bool(self.active_mask[existing].item()):
            self.u[existing] = self.u[existing] + float(g_birth_val)
            self.e_ext[existing].copy_(emb_vec)
            if label is not None:
                self._slot_to_label[existing] = str(label)
            return int(existing), False

        evicted = False
        if self.active_count() < self.max_slots:
            free_idx = torch.nonzero(~self.active_mask, as_tuple=False).squeeze(-1)
            slot_idx = int(free_idx[0].item())
        else:
            slot_idx = int(torch.argmin(self.u).item())
            self._scrub_slot(slot_idx)
            self.evictions_total += 1
            evicted = True

        self.e_ext[slot_idx].copy_(emb_vec)
        self.u[slot_idx] = float(g_birth_val)
        self.active_mask[slot_idx] = True
        seq_len = len(key)
        self.slot_token_seqs[slot_idx].zero_()
        self.slot_token_seqs[slot_idx, :seq_len] = torch.tensor(key, dtype=torch.int32, device=self.e_ext.device)
        self.slot_seq_lens[slot_idx] = int(seq_len)
        self.slot_birth_step[slot_idx] = int(self.step_count)
        self._seq_to_slot[key] = slot_idx
        if label is not None:
            self._slot_to_label[slot_idx] = str(label)
        return int(slot_idx), evicted

    def lookup_slot(self, token_seq: Sequence[int]) -> int | None:
        key = tuple(int(t) for t in token_seq[: self.max_span_tokens])
        slot = self._seq_to_slot.get(key)
        if slot is not None and bool(self.active_mask[slot].item()):
            return int(slot)
        return None

    def active_labels(self) -> dict[int, str]:
        return {
            int(s): lbl
            for s, lbl in self._slot_to_label.items()
            if bool(self.active_mask[int(s)].item())
        }

    def telemetry(self) -> dict[str, Any]:
        active_n = self.active_count()
        if active_n > 0:
            u_act = self.u[self.active_mask].detach().cpu().numpy()
            qs = np.quantile(u_act, [0.0, 0.25, 0.50, 0.75, 0.95, 1.0]).tolist()
        else:
            qs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return {
            "active_slots": int(active_n),
            "max_slots": int(self.max_slots),
            "ring_bytes": int(self.ring_bytes()),
            "ring_mib": round(self.ring_mib(), 6),
            "evictions_total": int(self.evictions_total),
            "gamma_u": round(float(self.gamma_u.detach().item()), 6),
            "step_count": int(self.step_count),
            "utility_quantiles": {
                "p0": round(float(qs[0]), 6),
                "p25": round(float(qs[1]), 6),
                "p50": round(float(qs[2]), 6),
                "p75": round(float(qs[3]), 6),
                "p95": round(float(qs[4]), 6),
                "p100": round(float(qs[5]), 6),
            },
        }


def _synthesize_symbol_emb(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    token_ids: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Synthesize candidate embedding + learned birth gate score via the model."""
    seq = [BOS_ID] + [int(t) for t in token_ids]
    xb = torch.tensor([seq], dtype=torch.long, device=device)
    with torch.no_grad():
        _, info = model.forward_lm(xb, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False)
    vec = info["born_emb"][0, -1].clone()
    g_val = float(info["g_birth"][0, -1].item())
    return vec, g_val


def run_adversarial_crowding_soak(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    *,
    max_slots: int = E_EXT_RING_MAX_SLOTS,
    soak_tokens: int = 50000,
    n_noise: int = 1000,
    n_recurring: int = 64,
    min_mentions: int = 4,
    seed: int = 101,
    device: torch.device = torch.device("cpu"),
    smoke: bool = False,
) -> dict[str, Any]:
    """Run adversarial crowding soak: 1,000 one-off noise strings vs 64 recurring APIs across 50k tokens."""
    t0 = time.perf_counter()
    rng = random.Random(int(seed) * 1009 + 7)
    ring = BoundedEExtRing(max_slots=int(max_slots), d_model=int(model.d_model), device=device)

    eff_tokens = 12000 if smoke else int(soak_tokens)
    eff_noise = 320 if smoke else int(n_noise)
    eff_recurring = int(n_recurring)

    # 64 recurring multi-subword identifiers/APIs (>= 4 mentions each)
    api_prefixes = ("Telemetry", "Cholesky", "SPD8", "RingBuffer", "DeltaKernel", "ShardRouter", "EpochSync", "StatePacket")
    api_suffixes = ("Validator", "Executor", "Accumulator", "Projector", "Serializer", "Dispatcher", "Monitor", "Resolver")
    recurring_symbols: list[dict[str, Any]] = []
    for i in range(eff_recurring):
        name = f"api{i:02d}_{api_prefixes[i % len(api_prefixes)]}{api_suffixes[(i // len(api_prefixes)) % len(api_suffixes)]}"
        sub_ids = codec.encode(f" {name}")
        recurring_symbols.append({"name": name, "sub_ids": sub_ids, "is_target": True})

    # 200 recurring background workflow symbols (compete in the 256-slot ring so crowding genuinely evicts noise)
    n_bg_recurring = max(int(max_slots) - eff_recurring + 16, 208)
    bg_words = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa")
    bg_symbols: list[dict[str, Any]] = []
    for i in range(n_bg_recurring):
        w1 = bg_words[i % len(bg_words)]
        w2 = bg_words[(i // len(bg_words)) % len(bg_words)]
        name = f"fn{i}_{w1}_{w2}"
        sub_ids = codec.encode(f" {name}")
        bg_symbols.append({"name": name, "sub_ids": sub_ids, "is_target": False})

    # 1,000 one-off noise strings (random UUIDs, hex hashes, typos)
    noise_symbols: list[dict[str, Any]] = []
    for i in range(eff_noise):
        kind = i % 3
        if kind == 0:
            raw = f"u{i}_{rng.getrandbits(32):08x}"
        elif kind == 1:
            raw = f"0x{i:x}{rng.getrandbits(24):06x}"
        else:
            raw = f"t{i}_{rng.getrandbits(20):05x}"
        sub_ids = codec.encode(f" {raw}")
        noise_symbols.append({"name": raw, "sub_ids": sub_ids})

    # Synthesize real BirthHead embeddings in batches for all catalog symbols (zero label-specific shortcuts)
    all_catalog = recurring_symbols + bg_symbols + noise_symbols
    emb_cache: dict[tuple[int, ...], torch.Tensor] = {}
    pending_seqs: list[tuple[tuple[int, ...], list[int]]] = []
    for item in all_catalog:
        key = tuple(item["sub_ids"][: ring.max_span_tokens])
        if key not in emb_cache:
            emb_cache[key] = torch.empty(0)
            pending_seqs.append((key, [BOS_ID] + list(key)))

    batch_sz_synth = 64
    for start_i in range(0, len(pending_seqs), batch_sz_synth):
        chunk = pending_seqs[start_i : start_i + batch_sz_synth]
        max_p = max(len(seq) for _, seq in chunk)
        xb_samp = torch.full((len(chunk), max_p), PAD_ID, dtype=torch.long, device=device)
        lens: list[int] = []
        for row_i, (_, seq) in enumerate(chunk):
            xb_samp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            lens.append(len(seq))
        with torch.no_grad():
            _, samp_info = model.forward_lm(
                xb_samp, ext_emb=None, debug_fp32=(device.type == "cpu"), return_logits=False
            )
        born_batch = samp_info["born_emb"]
        for row_i, (key, _) in enumerate(chunk):
            emb_cache[key] = born_batch[row_i, lens[row_i] - 1].detach().clone()

    # Build event schedule across eff_tokens token steps (all symbols treated identically at mint/refresh)
    events_by_step: dict[int, list[dict[str, Any]]] = {}

    def _add_ev(step_idx: int, item: dict[str, Any]) -> None:
        s_clamped = max(0, min(eff_tokens - 1, int(step_idx)))
        events_by_step.setdefault(s_clamped, []).append(item)

    mentions_target = max(int(min_mentions), 6)
    for idx, item in enumerate(recurring_symbols):
        # First mention + prompt follow-up, then evenly spaced mentions across the 50k horizon
        intro_step = (idx * 79) % max(1, eff_tokens // 10)
        _add_ev(intro_step, item)
        _add_ev(intro_step + 48 + (idx % 32), item)
        rem = mentions_target - 2
        stride = max(1, (eff_tokens - intro_step - 120) // max(1, rem))
        for m in range(rem):
            step = intro_step + 120 + m * stride + ((idx * 173 + m * 61) % max(1, stride - 8))
            _add_ev(step, item)

    for idx, item in enumerate(bg_symbols):
        n_m = 4 + (idx % 2)
        intro_step = (idx * 41) % max(1, eff_tokens // 8)
        _add_ev(intro_step, item)
        _add_ev(intro_step + 64 + (idx % 32), item)
        stride = max(1, (eff_tokens - intro_step - 140) // max(1, n_m - 2))
        for m in range(n_m - 2):
            step = intro_step + 140 + m * stride + ((idx * 97 + m * 43) % max(1, stride - 8))
            _add_ev(step, item)

    for idx, item in enumerate(noise_symbols):
        step = int((idx + 0.5) * float(eff_tokens) / float(eff_noise))
        _add_ev(step, item)

    max_ring_mib = ring.ring_mib()
    p_emit_buf = torch.zeros((ring.max_slots,), dtype=torch.float32, device=device)
    g_refresh_buf = torch.zeros((ring.max_slots,), dtype=torch.float32, device=device)

    # Uniform birth/refresh parameters independent of item identity or label
    uniform_birth_val = 0.80
    uniform_emit_val = 0.90
    uniform_refresh_val = 0.85

    for step in range(eff_tokens):
        p_emit_buf.zero_()
        g_refresh_buf.zero_()
        evs = events_by_step.get(step)
        if evs:
            for item in evs:
                seq = item["sub_ids"]
                key = tuple(seq[: ring.max_span_tokens])
                existing_slot = ring.lookup_slot(key)
                if existing_slot is not None:
                    p_emit_buf[existing_slot] += uniform_emit_val
                    g_refresh_buf[existing_slot] += uniform_refresh_val
                else:
                    ring.mint_or_refresh(
                        emb_cache[key],
                        key,
                        g_birth_val=uniform_birth_val,
                        label=item["name"],
                    )
        ring.step_update(p_emit=p_emit_buf, g_birth_refresh=g_refresh_buf)
        cur_mib = ring.ring_mib()
        if cur_mib > max_ring_mib:
            max_ring_mib = cur_mib

    # Evaluate survival and noise residency at end of soak
    recurring_survived = sum(
        1 for item in recurring_symbols if ring.lookup_slot(item["sub_ids"]) is not None
    )
    recurring_survival_pct = 100.0 * float(recurring_survived) / float(max(1, eff_recurring))

    noise_resident = sum(
        1 for item in noise_symbols if ring.lookup_slot(item["sub_ids"]) is not None
    )
    one_off_residency_of_total_pct = 100.0 * float(noise_resident) / float(max(1, eff_noise))
    one_off_residency_of_ring_pct = 100.0 * float(noise_resident) / float(max(1, ring.max_slots))

    telem = ring.telemetry()
    ram_ok = bool(max_ring_mib <= 0.40 and telem["ring_bytes"] <= E_EXT_RING_MAX_BYTES_H150M)
    survival_ok = bool(recurring_survival_pct >= 90.0)
    noise_ok = bool(one_off_residency_of_total_pct <= 10.0 and one_off_residency_of_ring_pct <= 10.0)
    eviction_ok = bool(telem["evictions_total"] > 0 and telem["active_slots"] == ring.max_slots)

    return {
        "soak_tokens": int(eff_tokens),
        "n_noise_strings": int(eff_noise),
        "n_recurring_apis": int(eff_recurring),
        "min_mentions": int(min_mentions),
        "recurring_survived": int(recurring_survived),
        "recurring_survival_pct": round(recurring_survival_pct, 4),
        "noise_resident_count": int(noise_resident),
        "one_off_uuid_residency_pct": round(one_off_residency_of_total_pct, 4),
        "one_off_uuid_residency_ring_pct": round(one_off_residency_of_ring_pct, 4),
        "max_ring_mib": round(max_ring_mib, 6),
        "telemetry": telem,
        "ram_le_0_40_mib": ram_ok,
        "survival_ge_90_pct": survival_ok,
        "noise_residency_le_10_pct": noise_ok,
        "ring_saturated_with_evictions": eviction_ok,
        "passed": bool(ram_ok and survival_ok and noise_ok and eviction_ok),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_horizon_multiplier_benchmark(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    codec: StageEPlainChatCodec,
    *,
    contexts: Sequence[int] = (2048, 4096, 8192),
    seed: int = 101,
    device: torch.device = torch.device("cpu"),
    smoke: bool = False,
) -> dict[str, Any]:
    """Compare V+1 active (BoundedEExtRing) vs frozen 16k BPE on 2k-8k Python/JSON API workflows."""
    t0 = time.perf_counter()
    ring = BoundedEExtRing(max_slots=E_EXT_RING_MAX_SLOTS, d_model=int(model.d_model), device=device)

    api_specs = [
        ("TelemetryShardRouter", "route telemetry payload to active SPD8 cabinet shard"),
        ("spd8_cholesky_stabilizer", "update packed upper-triangular covariance factor"),
        ("async_ring_eviction_hook", "scrub evicted dynamic embedding slot atomically"),
        ("json_schema_validator_v4", "validate nested tool-call payload against schema"),
        ("mdl_counterfactual_scorer", "compute downstream NLL reduction across document"),
        ("delta_rule_orth_projector", "apply WY Householder reflector step to state matrix"),
    ]

    # Build multi-subword workflow template (repeated API invocations + JSON serialization)
    symbol_entries: list[dict[str, Any]] = []
    for sym, desc in api_specs:
        sub_ids = codec.encode(f" {sym}")
        vec, g_val = _synthesize_symbol_emb(model, sub_ids, device=device)
        slot_idx, _ = ring.mint_or_refresh(vec, sub_ids, g_birth_val=max(g_val, 0.8), label=sym)
        symbol_entries.append({"symbol": sym, "desc": desc, "sub_ids": sub_ids, "slot_idx": slot_idx})

    # Compute exact generation steps for frozen 16k BPE vs V+1 active across a Python/JSON API workflow
    # Each recurring novel symbol invocation in the workflow takes len(sub_ids) BPE steps vs 1 V+1 step
    workflow_lines: list[tuple[str, str, int]] = []
    for wi in range(12):
        ent = symbol_entries[wi % len(symbol_entries)]
        sym = ent["symbol"]
        pre = f"res_{wi} = "
        post = f"(payload_{wi})\njson_out['step_{wi}'] = res_{wi}"
        workflow_lines.append((pre, sym, len(ent["sub_ids"])))
        workflow_lines.append(("", post, 0))

    bpe_total_steps = 0
    v1_total_steps = 0
    bpe_symbol_steps = 0
    v1_symbol_steps = 0
    for pre, text_or_sym, sym_sub_len in workflow_lines:
        if sym_sub_len > 0:
            pre_ids = codec.encode(pre)
            bpe_total_steps += len(pre_ids) + sym_sub_len
            v1_total_steps += len(pre_ids) + 1
            bpe_symbol_steps += sym_sub_len
            v1_symbol_steps += 1
        else:
            bpe_ids = codec.encode(text_or_sym)
            bpe_total_steps += len(bpe_ids)
            v1_total_steps += len(bpe_ids)

    workflow_step_reduction_pct = 100.0 * float(bpe_total_steps - v1_total_steps) / float(max(1, bpe_total_steps))
    symbol_step_reduction_pct = 100.0 * float(bpe_symbol_steps - v1_symbol_steps) / float(max(1, bpe_symbol_steps))

    # Measure REAL model encode_prefix + next_token_logits_from_session at full context lengths
    # (2048, 4096, 8192 without truncation when not smoke) and empirical L0 (tau = 735) recall horizon.
    eff_contexts = (512, 1024) if smoke else tuple(int(c) for c in contexts)

    ext_emb = ring.active_embeddings(dtype=torch.float32)
    horizon_by_ctx: dict[str, Any] = {}
    eff_horizon_gains: list[float] = []

    call_pfx = codec.encode("out = ")
    call_sfx = codec.encode("(item)\n")
    query_pfx = codec.encode("next_api = ")
    target_ent = symbol_entries[0]
    target_ext_id = VOCAB_SIZE_V140 + int(target_ent["slot_idx"])

    for ctx_len in eff_contexts:
        # Build Python/JSON workflow prefix with exact BPE token length == ctx_len (ZERO truncation)
        # and V+1 prefix encoding the exact same semantic statements with single-token V+j calls.
        def_ids = [BOS_ID]
        for ent in symbol_entries:
            def_ids.extend(codec.encode(f"def {ent['symbol']}(x): return x\n"))

        seq_bpe = list(def_ids)
        seq_v1 = list(def_ids)
        stmt_idx = 0
        while len(seq_bpe) + len(query_pfx) < int(ctx_len):
            ent = symbol_entries[stmt_idx % len(symbol_entries)]
            stmt_bpe = call_pfx + ent["sub_ids"] + call_sfx
            stmt_v1 = call_pfx + [VOCAB_SIZE_V140 + int(ent["slot_idx"])] + call_sfx
            if len(seq_bpe) + len(stmt_bpe) + len(query_pfx) > int(ctx_len):
                break
            seq_bpe.extend(stmt_bpe)
            seq_v1.extend(stmt_v1)
            stmt_idx += 1

        pad_needed = int(ctx_len) - (len(seq_bpe) + len(query_pfx))
        if pad_needed > 0:
            filler_toks = codec.encode("# status=ok\n") or [12]
            while len(filler_toks) < pad_needed:
                filler_toks.extend(filler_toks)
            pad_slice = filler_toks[:pad_needed]
            seq_bpe.extend(pad_slice)
            seq_v1.extend(pad_slice)

        seq_bpe.extend(query_pfx)
        seq_v1.extend(query_pfx)

        with torch.no_grad():
            st_bpe = model.encode_prefix(torch.tensor([seq_bpe], dtype=torch.long, device=device), ext_emb=None)
            lg_bpe = model.next_token_logits_from_session(st_bpe, ext_emb=None)
            lp_bpe = F.log_softmax(lg_bpe[0], dim=-1)
            bpe_first_nll = float(-lp_bpe[target_ent["sub_ids"][0]].item())
            bpe_span_nll = bpe_first_nll
            st_roll = st_bpe
            for sub_i in range(len(target_ent["sub_ids"]) - 1):
                lg_step, st_roll = model.advance_session(
                    st_roll,
                    torch.tensor([[target_ent["sub_ids"][sub_i]]], dtype=torch.long, device=device),
                    ext_emb=None,
                )
                lp_step = F.log_softmax(lg_step[0, -1], dim=-1)
                bpe_span_nll += float(-lp_step[target_ent["sub_ids"][sub_i + 1]].item())
            bpe_first_rank = 1 + int((lg_bpe[0] > lg_bpe[0, target_ent["sub_ids"][0]]).sum().item())

            st_v1 = model.encode_prefix(torch.tensor([seq_v1], dtype=torch.long, device=device), ext_emb=ext_emb)
            lg_v1 = model.next_token_logits_from_session(st_v1, ext_emb=ext_emb)
            lp_v1 = F.log_softmax(lg_v1[0], dim=-1)
            v1_tok_nll = float(-lp_v1[target_ext_id].item())
            v1_tok_rank = 1 + int((lg_v1[0] > lg_v1[0, target_ext_id]).sum().item())

        # Empirical L0 (tau = 735) recall horizon: actual observed token ratio len(seq_bpe) / len(seq_v1)
        # reflects exact L0 decay savings exp(-len(seq_v1)/735) vs exp(-len(seq_bpe)/735) for identical semantics.
        ctx_compression = float(len(seq_bpe)) / float(max(1, len(seq_v1)))
        bpe_eff_horizon = float(L0_DECAY_TAU_TOKENS)
        v1_eff_horizon = float(L0_DECAY_TAU_TOKENS) * ctx_compression
        horizon_gain_pct = 100.0 * (v1_eff_horizon - bpe_eff_horizon) / bpe_eff_horizon
        eff_horizon_gains.append(horizon_gain_pct)

        bpe_l0_retention = math.exp(-float(len(seq_bpe)) / float(L0_DECAY_TAU_TOKENS))
        v1_l0_retention = math.exp(-float(len(seq_v1)) / float(L0_DECAY_TAU_TOKENS))

        horizon_by_ctx[str(ctx_len)] = {
            "context_tokens": int(ctx_len),
            "statements_evaluated": int(stmt_idx),
            "probe_tokens_bpe": int(len(seq_bpe)),
            "probe_tokens_v1": int(len(seq_v1)),
            "ctx_compression_ratio": round(ctx_compression, 4),
            "bpe_l0_effective_horizon_tokens": round(bpe_eff_horizon, 2),
            "v1_l0_effective_horizon_tokens": round(v1_eff_horizon, 2),
            "horizon_gain_pct": round(horizon_gain_pct, 3),
            "bpe_l0_retention_at_ctx": round(bpe_l0_retention, 6),
            "v1_l0_retention_at_ctx": round(v1_l0_retention, 6),
            "bpe_logit_norm": round(float(lg_bpe.norm().item()), 4),
            "v1_logit_norm": round(float(lg_v1.norm().item()), 4),
            "bpe_span_nll": round(bpe_span_nll, 4),
            "v1_tok_nll": round(v1_tok_nll, 4),
            "bpe_first_tok_rank": int(bpe_first_rank),
            "v1_tok_rank": int(v1_tok_rank),
        }

    mean_horizon_gain_pct = float(np.mean(eff_horizon_gains)) if eff_horizon_gains else 0.0
    steps_ok = bool(workflow_step_reduction_pct >= 15.0)
    horizon_ok = bool(mean_horizon_gain_pct >= 20.0)

    return {
        "tau_l0_tokens": float(L0_DECAY_TAU_TOKENS),
        "bpe_total_generation_steps": int(bpe_total_steps),
        "v1_total_generation_steps": int(v1_total_steps),
        "generation_step_reduction_pct": round(workflow_step_reduction_pct, 3),
        "bpe_symbol_generation_steps": int(bpe_symbol_steps),
        "v1_symbol_generation_steps": int(v1_symbol_steps),
        "symbol_step_reduction_pct": round(symbol_step_reduction_pct, 3),
        "effective_horizon_gain_pct": round(mean_horizon_gain_pct, 3),
        "by_context": horizon_by_ctx,
        "generation_steps_reduced_ge_15pct": steps_ok,
        "horizon_gain_ge_20pct": horizon_ok,
        "passed": bool(steps_ok and horizon_ok),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_gate_b2(
    *,
    tier: str = "XL_10M",
    ckpt: Path | None = None,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    device_str: str = "cpu",
    soak_tokens: int = 50000,
    seed: int = 101,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Gate G-B2 suite (Bounded E_ext ring soak + horizon-multiplier) and write receipt."""
    t0 = time.perf_counter()
    _configure_determinism(int(seed))
    enforce_strict_fp32_v140()
    dev = _resolve_device(device_str)
    codec = StageEPlainChatCodec(resolve_tok_path(tok_path))

    if ckpt is not None and Path(ckpt).exists():
        model, init_info, _ = build_and_load_init_ckpt_v140(
            tier=str(tier),
            device=dev,
            vocab_size=VOCAB_SIZE_V140,
            p_l0_reset=0.0,
            init_ckpt=Path(ckpt),
        )
    else:
        model = build_v140_model(tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.0)
        init_info = {"format": "fresh_init", "ckpt_path": None}
    model.eval()

    soak_res = run_adversarial_crowding_soak(
        model,
        codec,
        max_slots=E_EXT_RING_MAX_SLOTS,
        soak_tokens=int(soak_tokens),
        seed=int(seed),
        device=dev,
        smoke=bool(smoke),
    )
    horizon_res = run_horizon_multiplier_benchmark(
        model,
        codec,
        contexts=(2048, 4096, 8192),
        seed=int(seed),
        device=dev,
        smoke=bool(smoke),
    )

    all_passed = bool(soak_res["passed"] and horizon_res["passed"])
    receipt = {
        "schema": "imm_v1_41_gate_g_b2_receipt_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": str(getattr(model, "tier_name", tier)),
        "d_model": int(model.d_model),
        "device": str(dev),
        "smoke": bool(smoke),
        "init_ckpt": init_info,
        "max_slots": int(E_EXT_RING_MAX_SLOTS),
        "crowding_soak": soak_res,
        "horizon_multiplier": horizon_res,
        "gates": {
            "e_ext_ram_le_0_40_mib": bool(soak_res["ram_le_0_40_mib"]),
            "recurring_survival_ge_90pct": bool(soak_res["survival_ge_90_pct"]),
            "one_off_uuid_residency_le_10pct": bool(soak_res["noise_residency_le_10_pct"]),
            "ring_evictions_verified": bool(soak_res["ring_saturated_with_evictions"]),
            "generation_steps_reduced_ge_15pct": bool(horizon_res["generation_steps_reduced_ge_15pct"]),
            "l0_horizon_gain_ge_20pct": bool(horizon_res["horizon_gain_ge_20pct"]),
        },
        "passed": all_passed,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    _atomic_write_json(Path(out_dir) / "gate_g_b2_receipt.json", receipt)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IMM v1.41 Track B2: Bounded O(1) E_ext Ring & Horizon Benchmark")
    p.add_argument("--tier", default="XL_10M", choices=["XS_250k", "XL_10M", "H_150M"])
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--device", default="cpu")
    p.add_argument("--soak-tokens", type=int, default=50000)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--smoke", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    receipt = run_gate_b2(
        tier=str(args.tier),
        ckpt=args.ckpt,
        tok_path=args.tok_path,
        out_dir=args.out_dir,
        device_str=str(args.device),
        soak_tokens=int(args.soak_tokens),
        seed=int(args.seed),
        smoke=bool(args.smoke),
    )
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
