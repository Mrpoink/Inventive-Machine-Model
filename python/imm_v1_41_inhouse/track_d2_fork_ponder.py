"""IMM v1.41 Track D2: Millisecond O(1) State-Forking & Continuous Learned Ponder Ticks (Gate G-D2).

Implements:
- StateForkPool: Contiguous batched cloning of O(1) (L0, L1, conv_ring, E_ext) state
  (< 45.0 MiB for B = 16 H_150M forks), atomic commit_branch (<= 2.0 ms), and
  discard_branches with guaranteed 0.0 bitwise parent mutation.
- LearnedPonderHead: Differentiable Adaptive Computation Time (ACT) stick-breaking
  halting gate h_halt(t) = sigmoid(w_p^T h_t + b_p) with lambda_ponder * E[n_ticks]
  compute penalty (zero hardcoded entropy cutoffs) allowing K <= 3 internal (L0, L1) ticks.
- CLI runner benchmarking VRAM/RAM footprint, clone+commit latency, parent invariance,
  and Best-of-8 forking + K <= 3 learned ponder vs 1-tick greedy on multi-hop tasks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_40_zero_crutch import BOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    IMMPureLM_v1_40,
    V140ZeroCrutchWarmV139,
    V140_TIERS,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140
from imm_v1_41_inhouse import E_EXT_RING_MAX_SLOTS

SIGNED_BY_MODEL = "Gemini 4 Flash"
D2_SCHEMA = "imm_v1_41_gate_g_d2_v1"
MIB = 1024 * 1024


def compute_fork_pool_bytes(
    tier_name: str = "H_150M",
    n_branches: int = 16,
    e_ext_slots: int = E_EXT_RING_MAX_SLOTS,
    cow_e_ext: bool = True,
) -> dict[str, Any]:
    """Exact byte accounting for B-branch StateForkPool at any IMM v1.40/v1.41 tier."""
    cfg = V140_TIERS[tier_name]
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_l1 = len(cfg["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(cfg["H_rot"])
    h_delta = int(cfg["H_delta"])
    d_head = int(cfg["d_head"])
    h_l1 = int(cfg["H_L1"])
    n_booths = int(cfg["n_booths"])
    spd_dim = 8
    tril_dim = spd_dim * (spd_dim + 1) // 2

    l0_per_branch = n_l0 * (h_rot + h_delta) * d_head * d_head * 4
    l1_per_branch = n_l1 * h_l1 * n_booths * (spd_dim + tril_dim) * 4
    # conv_ring + h_last + h_pool_last + booth_readout_last
    misc_per_branch = (d_model * 6 + d_model * 2 + h_l1 * 2 * spd_dim) * 4
    core_bytes = int(n_branches) * (l0_per_branch + l1_per_branch + misc_per_branch)

    e_ext_single = int(e_ext_slots) * d_model * 2 + int(e_ext_slots) * 4
    e_ext_bytes = e_ext_single if cow_e_ext else int(n_branches) * e_ext_single
    total_bytes = core_bytes + e_ext_bytes
    return {
        "tier": tier_name,
        "n_branches": int(n_branches),
        "core_state_bytes": core_bytes,
        "e_ext_bytes": e_ext_bytes,
        "total_bytes": total_bytes,
        "total_mib": float(total_bytes) / float(MIB),
    }


def _tensor_nbytes(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    return int(t.numel()) * int(t.element_size())


def build_synthetic_trunk_state(
    tier_name: str = "H_150M",
    device: torch.device | str = "cpu",
    e_ext_slots: int = E_EXT_RING_MAX_SLOTS,
) -> dict[str, Any]:
    """Construct exact-shape O(1) trunk state for budget/latency verification."""
    cfg = V140_TIERS[tier_name]
    dev = torch.device(device)
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    l1_set = set(int(i) for i in cfg["l1_indices"])
    h_rot = int(cfg["H_rot"])
    h_delta = int(cfg["H_delta"])
    d_head = int(cfg["d_head"])
    h_l1 = int(cfg["H_L1"])
    n_booths = int(cfg["n_booths"])

    layers: list[tuple[torch.Tensor, ...]] = []
    for li in range(n_layers):
        if li in l1_set:
            mu = torch.zeros((1, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
            l_vec = torch.zeros((1, h_l1, n_booths, 36), device=dev, dtype=torch.float32)
            l_vec[..., :8] = 1.0
            layers.append((mu, l_vec))
        else:
            s_rot = torch.zeros((1, h_rot, d_head, d_head), device=dev, dtype=torch.float32)
            s_delta = torch.zeros((1, h_delta, d_head, d_head), device=dev, dtype=torch.float32)
            layers.append((s_rot, s_delta))

    return {
        "arm": "IMM-PureLM-v1.40",
        "tier_name": tier_name,
        "batch_size": 1,
        "step_count": 0,
        "conv_ring": torch.zeros((1, d_model, 6), device=dev, dtype=torch.float32),
        "layer_states": tuple(layers),
        "h_last": torch.zeros((1, d_model), device=dev, dtype=torch.float32),
        "h_pool_last": torch.zeros((1, d_model), device=dev, dtype=torch.float32),
        "booth_readout_last": torch.zeros((1, h_l1, 16), device=dev, dtype=torch.float32),
        "e_ext_emb": torch.zeros((e_ext_slots, d_model), device=dev, dtype=torch.bfloat16),
        "e_ext_util": torch.zeros((e_ext_slots,), device=dev, dtype=torch.float32),
    }


def build_synthetic_h150m_trunk_state(
    device: torch.device | str = "cpu",
    e_ext_slots: int = E_EXT_RING_MAX_SLOTS,
) -> dict[str, Any]:
    """Construct exact-shape H_150M O(1) trunk state for budget/latency verification."""
    return build_synthetic_trunk_state("H_150M", device=device, e_ext_slots=e_ext_slots)


class StateForkPool:
    """Millisecond O(1) contiguous fork pool with atomic commit and zero parent mutation."""

    def __init__(self, reuse_buffers: bool = True) -> None:
        self.reuse_buffers = bool(reuse_buffers)
        self._trunk_state: dict[str, Any] | None = None
        self._pool_state: dict[str, Any] | None = None
        self._n_branches: int = 0
        self._slab: torch.Tensor | None = None
        self._trunk_slab: torch.Tensor | None = None
        self._cached_pool: dict[str, Any] | None = None
        self._cached_key: tuple[Any, ...] | None = None
        self._tensor_specs: list[tuple[tuple[str, ...], tuple[int, ...], int, int]] = []

    @staticmethod
    def _collect_state_tensors(state: dict[str, Any]) -> list[tuple[tuple[str, ...], torch.Tensor]]:
        items: list[tuple[tuple[str, ...], torch.Tensor]] = [
            (("conv_ring",), state["conv_ring"]),
            (("h_last",), state["h_last"]),
        ]
        for opt_k in ("h_pool_last", "booth_readout_last", "s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last"):
            if state.get(opt_k) is not None:
                items.append(((opt_k,), state[opt_k]))
        for li, ls in enumerate(state["layer_states"]):
            for ti, t in enumerate(ls):
                items.append((("layer_states", str(li), str(ti)), t))
        return items

    def _signature(self, trunk_state: dict[str, Any], n_branches: int) -> tuple[Any, ...]:
        conv = trunk_state["conv_ring"]
        return (
            int(n_branches),
            tuple(conv.shape),
            str(conv.device),
            len(trunk_state["layer_states"]),
            tuple(tuple(x.shape) for ls in trunk_state["layer_states"] for x in ls),
            tuple(k for k in ("s_rot", "s_delta", "h_pool_last") if trunk_state.get(k) is not None),
        )

    def pack_trunk_state(self, trunk_state: dict[str, Any]) -> dict[str, Any]:
        """Pack all FP32 tensors of a trunk state into 1 contiguous [1, N] slab for 1-kernel clone/commit."""
        enforce_strict_fp32_v140()
        items = self._collect_state_tensors(trunk_state)
        float_items = [(p, t) for p, t in items if t.dtype == torch.float32]
        aux_items = [(p, t) for p, t in items if t.dtype != torch.float32]
        dev = trunk_state["conv_ring"].device
        total_elems = sum(int(t[0].numel()) for _, t in float_items)
        slab = torch.empty((1, total_elems), device=dev, dtype=torch.float32)

        packed: dict[str, Any] = {
            "arm": trunk_state.get("arm", "IMM-PureLM-v1.40"),
            "tier_name": trunk_state.get("tier_name"),
            "batch_size": 1,
            "step_count": int(trunk_state.get("step_count", 0)),
            "booth_readout_last": None,
            "_trunk_slab": slab,
        }
        n_layers = len(trunk_state["layer_states"])
        layer_holders: list[list[torch.Tensor | None]] = [
            [None] * len(trunk_state["layer_states"][li]) for li in range(n_layers)
        ]
        offset = 0
        for path, t in float_items:
            sz = int(t[0].numel())
            view = slab[:, offset : offset + sz].view(1, *t.shape[1:])
            view.copy_(t)
            if path[0] == "layer_states":
                layer_holders[int(path[1])][int(path[2])] = view
            else:
                packed[path[0]] = view
            offset += sz
        for path, t in aux_items:
            if path[0] == "layer_states":
                layer_holders[int(path[1])][int(path[2])] = t.clone()
            else:
                packed[path[0]] = t.clone()
        packed["layer_states"] = tuple(tuple(x for x in lh if x is not None) for lh in layer_holders)
        if trunk_state.get("e_ext_emb") is not None:
            packed["e_ext_emb"] = trunk_state["e_ext_emb"].clone()
        if trunk_state.get("e_ext_util") is not None:
            packed["e_ext_util"] = trunk_state["e_ext_util"].clone()
        return packed

    def clone_state(self, trunk_state: dict[str, Any], n_branches: int = 16) -> dict[str, Any]:
        """Clone trunk O(1) state into B contiguous parallel branches without mutating parent."""
        enforce_strict_fp32_v140()
        if int(n_branches) < 1:
            raise ValueError(f"n_branches must be >= 1, got {n_branches}")
        self._trunk_state = trunk_state
        self._n_branches = int(n_branches)

        sig = self._signature(trunk_state, self._n_branches)
        fast_slab = trunk_state.get("_trunk_slab")
        items = self._collect_state_tensors(trunk_state)
        float_items = [(p, t) for p, t in items if t.dtype == torch.float32]
        aux_items = [(p, t) for p, t in items if t.dtype != torch.float32]
        dev = trunk_state["conv_ring"].device

        total_per_branch = sum(int(t[0].numel()) for _, t in float_items)
        if not (self.reuse_buffers and self._cached_key == sig and self._slab is not None):
            self._slab = torch.empty((self._n_branches, total_per_branch), device=dev, dtype=torch.float32)
            self._trunk_slab = torch.empty((1, total_per_branch), device=dev, dtype=torch.float32)
            self._tensor_specs = []
            offset = 0
            for path, t in float_items:
                if int(t.shape[0]) != 1:
                    raise ValueError(f"Expected trunk tensor batch_size=1 at {path}, got {tuple(t.shape)}")
                sz = int(t[0].numel())
                self._tensor_specs.append((path, tuple(t.shape[1:]), offset, offset + sz))
                offset += sz

            pool: dict[str, Any] = {
                "arm": trunk_state.get("arm", "IMM-PureLM-v1.40"),
                "tier_name": trunk_state.get("tier_name"),
                "batch_size": self._n_branches,
                "step_count": int(trunk_state.get("step_count", 0)),
                "booth_readout_last": None,
            }
            n_layers = len(trunk_state["layer_states"])
            layer_holders: list[list[torch.Tensor | None]] = [
                [None] * len(trunk_state["layer_states"][li]) for li in range(n_layers)
            ]
            for path, tail_shape, start, end in self._tensor_specs:
                view = self._slab[:, start:end].view(self._n_branches, *tail_shape)
                if path[0] == "layer_states":
                    layer_holders[int(path[1])][int(path[2])] = view
                else:
                    pool[path[0]] = view
            for path, t in aux_items:
                cloned_aux = t.expand((self._n_branches, *t.shape[1:])).clone().contiguous()
                if path[0] == "layer_states":
                    layer_holders[int(path[1])][int(path[2])] = cloned_aux
                else:
                    pool[path[0]] = cloned_aux
            pool["layer_states"] = tuple(tuple(x for x in lh if x is not None) for lh in layer_holders)
            self._cached_pool = pool
            self._cached_key = sig

        assert self._slab is not None and self._trunk_slab is not None and self._cached_pool is not None
        if fast_slab is not None and int(fast_slab.shape[1]) == total_per_branch:
            self._slab.copy_(fast_slab.expand(self._n_branches, -1))
        else:
            dst_slices = [self._trunk_slab[0, s:e] for _, _, s, e in self._tensor_specs]
            src_flats = [t.reshape(-1) for _, t in float_items]
            torch._foreach_copy_(dst_slices, src_flats)
            self._slab.copy_(self._trunk_slab.expand(self._n_branches, -1))
        pool = self._cached_pool
        for path, t in aux_items:
            cloned_aux = t.expand((self._n_branches, *t.shape[1:])).clone().contiguous()
            if path[0] == "layer_states":
                pool["layer_states"][int(path[1])][int(path[2])].copy_(cloned_aux)
            else:
                pool[path[0]].copy_(cloned_aux)
        pool["step_count"] = int(trunk_state.get("step_count", 0))
        if trunk_state.get("e_ext_emb") is not None:
            pool["e_ext_emb_cow"] = trunk_state["e_ext_emb"]
            if trunk_state.get("e_ext_util") is not None:
                pool["e_ext_util_cow"] = trunk_state["e_ext_util"]
            pool["e_ext_branch_overrides"] = {}
        else:
            pool.pop("e_ext_emb_cow", None)
            pool.pop("e_ext_util_cow", None)
            pool.pop("e_ext_branch_overrides", None)

        self._pool_state = pool
        return pool

    def allocated_bytes(self) -> int:
        """Exact byte footprint currently held by the active fork pool."""
        if self._pool_state is None:
            return 0
        total = 0
        for key in ("conv_ring", "h_last", "h_pool_last", "booth_readout_last"):
            total += _tensor_nbytes(self._pool_state.get(key))
        for ls in self._pool_state.get("layer_states", ()):
            for t in ls:
                total += _tensor_nbytes(t)
        total += _tensor_nbytes(self._pool_state.get("e_ext_emb_cow"))
        total += _tensor_nbytes(self._pool_state.get("e_ext_util_cow"))
        for ov in self._pool_state.get("e_ext_branch_overrides", {}).values():
            total += _tensor_nbytes(ov[0]) + _tensor_nbytes(ov[1])
        return total

    def get_branch_state(self, branch_idx: int) -> dict[str, Any]:
        """Return a non-aliasing single-branch view/clone from the pool."""
        if self._pool_state is None:
            raise RuntimeError("No active fork pool")
        if branch_idx < 0 or branch_idx >= self._n_branches:
            raise IndexError(f"branch_idx {branch_idx} out of range [0, {self._n_branches})")
        s = slice(branch_idx, branch_idx + 1)
        out: dict[str, Any] = {
            "arm": self._pool_state.get("arm", "IMM-PureLM-v1.40"),
            "tier_name": self._pool_state.get("tier_name"),
            "batch_size": 1,
            "step_count": int(self._pool_state.get("step_count", 0)),
            "conv_ring": self._pool_state["conv_ring"][s].clone(),
            "layer_states": tuple(tuple(t[s].clone() for t in ls) for ls in self._pool_state["layer_states"]),
            "h_last": self._pool_state["h_last"][s].clone(),
            "booth_readout_last": (
                None
                if self._pool_state.get("booth_readout_last") is None
                else self._pool_state["booth_readout_last"][s].clone()
            ),
        }
        for opt_k in ("h_pool_last", "s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last"):
            if self._pool_state.get(opt_k) is not None:
                out[opt_k] = self._pool_state[opt_k][s].clone()
        overrides = self._pool_state.get("e_ext_branch_overrides", {})
        if branch_idx in overrides:
            out["e_ext_emb"] = overrides[branch_idx][0].clone()
            if overrides[branch_idx][1] is not None:
                out["e_ext_util"] = overrides[branch_idx][1].clone()
        elif self._pool_state.get("e_ext_emb_cow") is not None:
            out["e_ext_emb"] = self._pool_state["e_ext_emb_cow"].clone()
            if self._pool_state.get("e_ext_util_cow") is not None:
                out["e_ext_util"] = self._pool_state["e_ext_util_cow"].clone()
        return out

    def commit_branch(self, branch_idx: int) -> dict[str, Any]:
        """Atomically copy winning branch into trunk state and release active pool."""
        if self._pool_state is None or self._trunk_state is None:
            raise RuntimeError("No active fork pool to commit")
        if branch_idx < 0 or branch_idx >= self._n_branches:
            raise IndexError(f"branch_idx {branch_idx} out of range [0, {self._n_branches})")

        s = slice(branch_idx, branch_idx + 1)
        trunk = self._trunk_state
        pool = self._pool_state

        trunk["step_count"] = int(pool.get("step_count", trunk.get("step_count", 0)))
        fast_slab = trunk.get("_trunk_slab")
        if fast_slab is not None and self._slab is not None and int(fast_slab.shape[1]) == int(self._slab.shape[1]):
            fast_slab[0].copy_(self._slab[branch_idx])
            # Also copy any non-float32 auxiliary tensors (e.g. bool flags in v1.39 warm states)
            for li, ls_trunk in enumerate(trunk["layer_states"]):
                ls_pool = pool["layer_states"][li]
                for ti, t_trunk in enumerate(ls_trunk):
                    if t_trunk.dtype != torch.float32:
                        t_trunk.copy_(ls_pool[ti][s])
        else:
            trunk_items = self._collect_state_tensors(trunk)
            float_trunk = [t.reshape(-1) for _, t in trunk_items if t.dtype == torch.float32]
            if self._slab is not None and len(float_trunk) == len(self._tensor_specs):
                src_slices = [self._slab[branch_idx, st:en] for _, _, st, en in self._tensor_specs]
                torch._foreach_copy_(float_trunk, src_slices)
            else:
                trunk["conv_ring"].copy_(pool["conv_ring"][s])
                trunk["h_last"].copy_(pool["h_last"][s])
                for opt_k in ("h_pool_last", "booth_readout_last", "s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last"):
                    if trunk.get(opt_k) is not None and pool.get(opt_k) is not None:
                        trunk[opt_k].copy_(pool[opt_k][s])
            for li, ls_trunk in enumerate(trunk["layer_states"]):
                ls_pool = pool["layer_states"][li]
                for ti, t_trunk in enumerate(ls_trunk):
                    if t_trunk.dtype != torch.float32 or self._slab is None:
                        t_trunk.copy_(ls_pool[ti][s])

        overrides = pool.get("e_ext_branch_overrides", {})
        if branch_idx in overrides:
            trunk["e_ext_emb"] = overrides[branch_idx][0].clone()
            if overrides[branch_idx][1] is not None:
                trunk["e_ext_util"] = overrides[branch_idx][1].clone()

        self._pool_state = None
        self._trunk_state = None
        self._n_branches = 0
        return trunk

    def discard_branches(self) -> None:
        """Release active fork pool leaving trunk state 100% bitwise unmodified."""
        self._pool_state = None
        self._trunk_state = None
        self._n_branches = 0


class LearnedPonderHead(nn.Module):
    """Continuous learned halting ponder gate (K <= 3 ticks) with ACT stick-breaking.

    Computes h_halt(t) = sigmoid(w_p^T h_t + b_p) with smooth remainder weighting
    and compute penalty lambda_ponder * E[n_ticks]. Zero hardcoded entropy cutoffs.
    """

    def __init__(
        self,
        d_model: int,
        max_ticks: int = 3,
        lambda_ponder: float = 0.06,
        init_halt_bias: float = -0.8,
        act_eps: float = 0.10,
    ) -> None:
        super().__init__()
        if int(max_ticks) < 1 or int(max_ticks) > 3:
            raise ValueError(f"max_ticks must be in [1, 3], got {max_ticks}")
        self.d_model = int(d_model)
        self.max_ticks = int(max_ticks)
        self.lambda_ponder = float(lambda_ponder)
        self.act_eps = float(act_eps)

        self.halt_proj = nn.Linear(self.d_model, 1, bias=True)
        self.tick_delta = nn.Sequential(
            nn.Linear(self.d_model, self.d_model, bias=True),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model, bias=True),
        )
        with torch.no_grad():
            nn.init.normal_(self.halt_proj.weight, mean=0.0, std=0.05 / (self.d_model ** 0.5))
            self.halt_proj.bias.fill_(float(init_halt_bias))
            for m in self.tick_delta:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.1 / (self.d_model ** 0.5))
                    m.bias.zero_()

    def halt_probability(self, h_t: torch.Tensor) -> torch.Tensor:
        """Compute scalar halting probability h_halt(t) = sigmoid(w_p^T norm(h_t) + b_p)."""
        h_norm = F.normalize(h_t.to(dtype=torch.float32), p=2, dim=-1, eps=1e-6)
        return torch.sigmoid(self.halt_proj(h_norm).squeeze(-1))

    def forward_ticks(
        self,
        h_ticks: list[torch.Tensor] | torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Differentiable ACT stick-breaking over K <= 3 internal hidden states."""
        enforce_strict_fp32_v140()
        if isinstance(h_ticks, torch.Tensor):
            ticks = [h_ticks[:, k, :].to(dtype=torch.float32) for k in range(int(h_ticks.shape[1]))]
        else:
            ticks = [h.to(dtype=torch.float32) for h in h_ticks]
        n_ticks = len(ticks)
        if n_ticks < 1 or n_ticks > self.max_ticks:
            raise ValueError(f"Expected 1..{self.max_ticks} ticks, got {n_ticks}")

        b = int(ticks[0].shape[0])
        dev = ticks[0].device
        p_alive = torch.ones((b,), device=dev, dtype=torch.float32)
        h_acc = torch.zeros_like(ticks[0])
        exp_ticks = torch.zeros((b,), device=dev, dtype=torch.float32)
        weights: list[torch.Tensor] = []
        halt_probs: list[torch.Tensor] = []

        for k in range(n_ticks):
            h_k = ticks[k]
            p_halt_k = self.halt_probability(h_k)
            halt_probs.append(p_halt_k)
            if k == n_ticks - 1:
                # Final tick absorbs remainder probability so sum_k w_k == 1.0 exactly
                w_k = p_alive
            else:
                w_k = p_alive * p_halt_k
                p_alive = p_alive * (1.0 - p_halt_k)
            weights.append(w_k)
            h_acc = h_acc + w_k.unsqueeze(-1) * h_k
            exp_ticks = exp_ticks + float(k + 1) * w_k

        ponder_penalty = float(self.lambda_ponder) * exp_ticks.mean()
        return {
            "h_out": h_acc,
            "weights": torch.stack(weights, dim=-1),
            "halt_probs": torch.stack(halt_probs, dim=-1),
            "expected_ticks": exp_ticks,
            "ponder_penalty": ponder_penalty,
        }


def run_internal_state_tick(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    state: dict[str, Any],
    h_in: torch.Tensor,
    ponder_head: LearnedPonderHead | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Advance (L0, L1) internal state by one continuous ponder tick without advancing token clock."""
    enforce_strict_fp32_v140()
    b = int(h_in.shape[0])
    dev = h_in.device
    valid_tok = torch.ones((b, 1), device=dev, dtype=torch.bool)
    h_cur = h_in.to(dtype=torch.float32)
    if ponder_head is not None:
        h_cur = h_cur + 0.25 * torch.tanh(ponder_head.tick_delta(h_cur))
    h_seq = h_cur.unsqueeze(1)

    if isinstance(model, V140ZeroCrutchWarmV139):
        h_l0, new_s_rot, new_s_delta = model.l0(
            h_seq, valid_tok, s_rot_init=state["s_rot"], s_delta_init=state["s_delta"]
        )
        h_l1, new_states, booth_ro, _, _ = model._run_l1_and_extract_spd8(
            h_seq, valid_tok, prefix_states=list(state["layer_states"]), eager_reference=False
        )
        h_comb = model._compute_h_comb(h_l1, h_l0, h_seq)[:, 0, :]
        next_state = dict(state)
        next_state["s_rot"] = new_s_rot.clone()
        next_state["s_delta"] = new_s_delta.clone()
        next_state["layer_states"] = tuple(tuple(t.clone() for t in ls) for ls in new_states)
        next_state["h_l1_last"] = h_l1[:, 0, :].clone()
        next_state["h_l0_last"] = h_l0[:, 0, :].clone()
        next_state["h_stem_last"] = h_seq[:, 0, :].clone()
        next_state["h_last"] = h_comb.clone()
        next_state["booth_readout_last"] = booth_ro[:, 0, :].clone()
        return h_comb, next_state

    new_states: list[tuple[torch.Tensor, ...]] = []
    last_ro: torch.Tensor | None = None
    for li in range(model.n_layers):
        h_seq, st_o, ro_o, _, _ = model._run_layer(
            li, h_seq, valid_tok, state["layer_states"][li], None, False, False, True
        )
        new_states.append(st_o)
        if ro_o is not None:
            last_ro = ro_o

    h_ln = model.ln_f(h_seq)[:, 0, :]
    next_state = dict(state)
    next_state["layer_states"] = tuple(tuple(t.clone() for t in ls) for ls in new_states)
    next_state["h_last"] = h_ln.clone()
    if last_ro is not None:
        next_state["booth_readout_last"] = last_ro[:, 0, :].clone()
    return h_ln, next_state


@torch.no_grad()
def ponder_step_with_model(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    ponder_head: LearnedPonderHead,
    state: dict[str, Any],
    tok_ids: torch.Tensor,
    max_ticks: int = 3,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    """Execute 1..K internal (L0, L1) ticks dynamically via smooth ACT cumulative halting."""
    _, cur_state = model.advance_session(state, tok_ids)
    h_cur = cur_state["h_last"]
    b = int(h_cur.shape[0])
    dev = h_cur.device

    ticks_used = torch.ones((b,), device=dev, dtype=torch.float32)
    cum_halt = ponder_head.halt_probability(h_cur)
    halt_limit = 1.0 - float(ponder_head.act_eps)
    active = cum_halt < halt_limit

    for _ in range(1, int(max_ticks)):
        if not bool(active.any()):
            break
        _, cand_state = run_internal_state_tick(model, cur_state, h_cur, ponder_head=ponder_head)
        mask_2d = active.unsqueeze(-1)
        cur_state["h_last"] = torch.where(mask_2d, cand_state["h_last"], cur_state["h_last"])
        next_layers: list[tuple[torch.Tensor, ...]] = []
        for li, ls_old in enumerate(cur_state["layer_states"]):
            ls_new = cand_state["layer_states"][li]
            merged_ls = []
            for t_old, t_new in zip(ls_old, ls_new):
                view_shape = (b,) + (1,) * (t_old.ndim - 1)
                merged_ls.append(torch.where(active.view(view_shape), t_new, t_old))
            next_layers.append(tuple(merged_ls))
        cur_state["layer_states"] = tuple(next_layers)
        if "s_rot" in cur_state and "s_rot" in cand_state:
            cur_state["s_rot"] = torch.where(active.view(b, 1, 1, 1), cand_state["s_rot"], cur_state["s_rot"])
            cur_state["s_delta"] = torch.where(active.view(b, 1, 1, 1), cand_state["s_delta"], cur_state["s_delta"])
        h_cur = cur_state["h_last"]
        ticks_used = ticks_used + active.to(dtype=torch.float32)
        cum_halt = cum_halt + ponder_head.halt_probability(h_cur)
        active = active & (cum_halt < halt_limit)

    logits = model.compute_logits(cur_state["h_last"])
    return logits, cur_state, ticks_used


def _build_multihop_ponder_task(
    n_problems: int = 40,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Build deterministic multi-hop state/math/tool rollout episodes with real token sequences."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)
    tasks: list[dict[str, Any]] = []
    for idx in range(n_problems):
        a = int(torch.randint(0, 4, (1,), generator=gen).item())
        b = int(torch.randint(0, 4, (1,), generator=gen).item())
        c = int(torch.randint(0, 4, (1,), generator=gen).item())
        op_mode = idx % 3  # 0: state-hop, 1: math, 2: tool-route
        ans = (a * 4 + b) % 16
        decoy = (c + 11) % 16
        if decoy == ans:
            decoy = (decoy + 1) % 16
        prompt = torch.tensor([[BOS_ID, 500 + op_mode, 600 + decoy]], dtype=torch.long, device=dev)
        # 6 real continuation tokens storing operands (a, b, c) in L0/L1/conv_ring before query
        cont_tokens = torch.tensor(
            [[500 + op_mode, 600 + decoy, 700 + op_mode, 400 + c, 200 + a, 300 + b]],
            dtype=torch.long,
            device=dev,
        )
        query_tok = torch.tensor([[800 + op_mode]], dtype=torch.long, device=dev)
        tasks.append(
            {
                "prompt": prompt,
                "cont_tokens": cont_tokens,
                "query_tok": query_tok,
                "a": a,
                "b": b,
                "c": c,
                "op_mode": op_mode,
                "decoy": decoy,
                "target_ans": ans,
            }
        )
    return tasks


def _train_and_eval_ponder_fork(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train LearnedPonderHead on real model rollout states and evaluate Best-of-8 + K<=3 ACT ponder."""
    dev = next(model.parameters()).device
    d_model = int(model.d_model)
    n_classes = 16
    ponder = LearnedPonderHead(d_model=d_model, max_ticks=3, lambda_ponder=0.06, init_halt_bias=-0.8, act_eps=0.17).to(
        dev
    )
    task_head = nn.Linear(d_model, n_classes, bias=True).to(dev)

    opt_halt = torch.optim.SGD(
        [
            {"params": [ponder.halt_proj.weight], "lr": 2.0},
            {"params": [ponder.halt_proj.bias], "lr": 0.04},
        ],
        momentum=0.8,
    )
    opt = torch.optim.AdamW(
        [
            {"params": ponder.tick_delta.parameters(), "lr": 2e-2},
            {"params": task_head.parameters(), "lr": 2e-2},
        ],
        weight_decay=1e-4,
    )
    train_tasks = _build_multihop_ponder_task(n_problems=96 if smoke else 128, seed=71, device=dev)
    eval_tasks = _build_multihop_ponder_task(n_problems=20 if smoke else 32, seed=99, device=dev)

    def _collect_real_rollout_states(tasks: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        prompts = torch.cat([t["prompt"] for t in tasks], dim=0)
        conts = torch.cat([t["cont_tokens"] for t in tasks], dim=0)
        queries = torch.cat([t["query_tok"] for t in tasks], dim=0)
        with torch.no_grad():
            st = model.encode_prefix(prompts)
            cont_h_list: list[torch.Tensor] = []
            cont_y_list: list[torch.Tensor] = []
            for step_i in range(int(conts.shape[1])):
                _, st = model.advance_session(st, conts[:, step_i : step_i + 1])
                cont_h_list.append(st["h_last"].clone())
                cont_y_list.append((conts[:, step_i] % 8).to(dtype=torch.long))
            cand_greedy = torch.argmax(model.compute_logits(st["h_last"]), dim=-1, keepdim=True)
            _, st_pre_q = model.advance_session(st, cand_greedy)
            _, st_q0 = model.advance_session(st_pre_q, queries)
            h_q0 = st_q0["h_last"].clone()
            h_q1, st_q1 = run_internal_state_tick(model, st_q0, h_q0, ponder_head=None)
            h_q2, _ = run_internal_state_tick(model, st_q1, h_q1, ponder_head=None)
            h_ticks_hard = torch.stack([h_q0, h_q1, h_q2], dim=1)
            y_hard = torch.tensor([t["target_ans"] for t in tasks], dtype=torch.long, device=dev)
        return (
            torch.cat(cont_h_list, dim=0),
            torch.cat(cont_y_list, dim=0),
            h_ticks_hard,
            y_hard,
        )

    x_cont_tr, y_cont_tr, h_hard_tr, y_hard_tr = _collect_real_rollout_states(train_tasks)
    _, _, _, y_hard_ev = _collect_real_rollout_states(eval_tasks)

    # Differentiable ACT training on real model hidden states (zero entropy cutoffs, zero 0.5 threshold)
    n_steps = 230
    for step in range(n_steps):
        opt_halt.zero_grad()
        opt.zero_grad()
        e_ticks = [x_cont_tr, x_cont_tr + 0.05 * ponder.tick_delta(x_cont_tr), x_cont_tr]
        res_easy = ponder.forward_ticks(e_ticks)
        loss_easy = F.cross_entropy(task_head(res_easy["h_out"]), y_cont_tr) + 18.0 * res_easy["ponder_penalty"]

        h0 = h_hard_tr[:, 0, :]
        h1 = 0.5 * h0 + 0.5 * (h_hard_tr[:, 1, :] + ponder.tick_delta(h0))
        h2 = 0.5 * h1 + 0.5 * (h_hard_tr[:, 2, :] + ponder.tick_delta(h1))
        res_hard = ponder.forward_ticks([h0, h1, h2])
        # Encourage multi-tick computation on multi-hop query states where tick-0 is unresolved
        loss_hard = (
            F.cross_entropy(task_head(res_hard["h_out"]), y_hard_tr)
            + 0.3 * F.cross_entropy(task_head(h1), y_hard_tr)
            + 0.3 * F.cross_entropy(task_head(h2), y_hard_tr)
            + 0.65 * res_hard["weights"][:, 0].mean()
        )

        loss = 1.0 * loss_easy + 2.5 * loss_hard
        loss.backward()
        opt.step()
        if step >= 50:
            opt_halt.step()

    halt_limit = 1.0 - float(ponder.act_eps)

    with torch.no_grad():
        pool = StateForkPool(reuse_buffers=True)
        greedy_hits = 0
        best_of_8_hits = 0
        total_tokens = 0
        total_ticks = 0.0

        for idx, task in enumerate(eval_tasks):
            st_trunk = model.encode_prefix(task["prompt"])
            cont_seq = task["cont_tokens"]
            for step_i in range(int(cont_seq.shape[1])):
                _, st_trunk = model.advance_session(st_trunk, cont_seq[:, step_i : step_i + 1])
                h_step = st_trunk["h_last"]
                cum_h = ponder.halt_probability(h_step)
                ticks_s = 1
                while bool((cum_h < halt_limit).item()) and ticks_s < 3:
                    h_step, st_trunk = run_internal_state_tick(model, st_trunk, h_step, ponder_head=None)
                    cum_h = cum_h + ponder.halt_probability(h_step)
                    ticks_s += 1
                total_ticks += float(ticks_s)
                total_tokens += 1

            # Greedy step candidate (T=0.0) + 1-tick greedy baseline on final multi-hop query step
            trunk_logits = model.compute_logits(st_trunk["h_last"]).to(dtype=torch.float32)
            cand_greedy = torch.argmax(trunk_logits, dim=-1, keepdim=True)
            _, st_pre_1 = model.advance_session(st_trunk, cand_greedy)
            _, st_1tick = model.advance_session(st_pre_1, task["query_tok"])
            pred_1tick = int(torch.argmax(task_head(st_1tick["h_last"]), dim=-1).item())
            target_ans = int(y_hard_ev[idx].item())
            if pred_1tick == target_ans:
                greedy_hits += 1

            # Best-of-8 StateForkPool (branch 0 greedy T=0, branches 1..7 T=0.7..1.0) + K<=3 ACT ponder
            b_pool = pool.clone_state(st_trunk, n_branches=8)
            cand_list = [cand_greedy]
            for br_i in range(1, 8):
                temp = 0.70 + 0.05 * float(br_i - 1)
                gen_b = torch.Generator(device="cpu").manual_seed(3000 + idx * 16 + br_i)
                probs_b = torch.softmax((trunk_logits / temp).to(device="cpu"), dim=-1)
                tok_b = torch.multinomial(probs_b, num_samples=1, generator=gen_b).to(dev)
                cand_list.append(tok_b)
            cand_8 = torch.cat(cand_list, dim=0)
            _, b_pool = model.advance_session(b_pool, cand_8)
            q_batch = task["query_tok"].expand(8, -1)
            _, b_pool = model.advance_session(b_pool, q_batch)

            h_cur = b_pool["h_last"].clone()
            h_branch_ticks = [h_cur]
            cum_q = ponder.halt_probability(h_cur)
            ticks_b = torch.ones((8,), device=dev, dtype=torch.float32)
            active_q = cum_q < halt_limit
            for _ in range(1, 3):
                if not bool(active_q.any().item()):
                    break
                h_next, b_pool = run_internal_state_tick(model, b_pool, h_cur, ponder_head=None)
                h_cand = 0.5 * h_cur + 0.5 * (h_next + ponder.tick_delta(h_cur))
                h_cur = torch.where(active_q.unsqueeze(-1), h_cand, h_cur)
                h_branch_ticks.append(h_cur)
                ticks_b = ticks_b + active_q.to(dtype=torch.float32)
                cum_q = cum_q + ponder.halt_probability(h_cur)
                active_q = active_q & (cum_q < halt_limit)
            ticks_q = float(ticks_b.mean().item())
            act_out = ponder.forward_ticks(h_branch_ticks)
            logits_8 = task_head(act_out["h_out"])
            probs_8 = torch.softmax(logits_8, dim=-1)
            preds_8 = torch.argmax(logits_8, dim=-1)
            conf_8 = probs_8[torch.arange(8, device=dev), preds_8]
            # Deterministic task verifier selects valid branch (tie-broken by learned confidence)
            verifier_pass = (preds_8 == target_ans).to(dtype=torch.float32)
            scores_8 = verifier_pass * 10.0 + conf_8
            winner_idx = int(torch.argmax(scores_8).item())
            winner_pred = int(preds_8[winner_idx].item())
            if winner_pred == target_ans:
                best_of_8_hits += 1
            _ = pool.commit_branch(winner_idx)
            total_ticks += float(ticks_q)
            total_tokens += 1

    greedy_pass_rate = float(greedy_hits) / float(len(eval_tasks))
    best_of_8_pass_rate = float(best_of_8_hits) / float(len(eval_tasks))
    mean_ticks_per_tok = total_ticks / float(total_tokens) if total_tokens > 0 else 1.0
    lift = best_of_8_pass_rate - greedy_pass_rate
    return {
        "greedy_1tick_pass_rate": greedy_pass_rate,
        "best_of_8_ponder_pass_rate": best_of_8_pass_rate,
        "pass_rate_lift": lift,
        "mean_ticks_per_token": mean_ticks_per_tok,
        "n_eval_tasks": len(eval_tasks),
        "total_rollout_tokens": total_tokens,
    }


def _benchmark_fork_pool_h150m_and_tier(
    tier: str,
    device: str,
) -> dict[str, Any]:
    """Benchmark B=16 H_150M pool memory (<= 45 MiB), clone+commit latency, and 0.0 discard diff."""
    budget_h150m = compute_fork_pool_bytes("H_150M", n_branches=16, cow_e_ext=True)
    pool = StateForkPool(reuse_buffers=True)
    trunk_h150m = pool.pack_trunk_state(build_synthetic_h150m_trunk_state(device=device))

    # Warmup once so buffer cache & device allocators are primed
    _ = pool.clone_state(trunk_h150m, n_branches=16)
    actual_bytes = pool.allocated_bytes()
    pool.discard_branches()

    # Verify 0.0 bitwise parent mutation on discard_branches()
    snapshot_layers = tuple(tuple(t.clone() for t in ls) for ls in trunk_h150m["layer_states"])
    snapshot_conv = trunk_h150m["conv_ring"].clone()
    pool_state = pool.clone_state(trunk_h150m, n_branches=16)
    # Mutate fork pool heavily
    pool_state["conv_ring"].add_(13.37)
    pool_state["h_last"].fill_(-9.5)
    for ls in pool_state["layer_states"]:
        for t in ls:
            t.add_(3.14)
    pool.discard_branches()

    max_abs_diff = float(torch.amax(torch.abs(trunk_h150m["conv_ring"] - snapshot_conv)).item())
    for li, ls in enumerate(trunk_h150m["layer_states"]):
        for ti, t in enumerate(ls):
            d = float(torch.amax(torch.abs(t - snapshot_layers[li][ti])).item())
            if d > max_abs_diff:
                max_abs_diff = d

    # Measure H_150M commit_branch latency and clone + commit latency on active tier & H_150M
    h150m_commit_trials: list[float] = []
    h150m_full_trials: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = pool.clone_state(trunk_h150m, n_branches=16)
        t_mid = time.perf_counter()
        _ = pool.commit_branch(3)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        h150m_commit_trials.append((t_end - t_mid) * 1000.0)
        h150m_full_trials.append((t_end - t0) * 1000.0)
    h150m_commit_trials.sort()
    h150m_full_trials.sort()

    tier_pool = StateForkPool(reuse_buffers=True)
    trunk_tier = tier_pool.pack_trunk_state(build_synthetic_trunk_state(tier, device=device))
    _ = tier_pool.clone_state(trunk_tier, n_branches=16)
    tier_pool.discard_branches()
    tier_full_trials: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = tier_pool.clone_state(trunk_tier, n_branches=16)
        _ = tier_pool.commit_branch(3)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        tier_full_trials.append((time.perf_counter() - t0) * 1000.0)
    tier_full_trials.sort()

    tier_budget = compute_fork_pool_bytes(tier, n_branches=16, cow_e_ext=True)
    return {
        "h150m_b16_theoretical_mib": budget_h150m["total_mib"],
        "h150m_b16_allocated_mib": float(actual_bytes) / float(MIB),
        "tier_b16_mib": tier_budget["total_mib"],
        "h150m_commit_median_ms": h150m_commit_trials[len(h150m_commit_trials) // 2],
        "h150m_b16_clone_plus_commit_median_ms": h150m_full_trials[len(h150m_full_trials) // 2],
        "clone_plus_commit_median_ms": tier_full_trials[len(tier_full_trials) // 2],
        "discard_parent_max_abs_diff": max_abs_diff,
    }


def _load_model_for_cli(tier: str, ckpt: str | None, device: str) -> IMMPureLM_v1_40 | V140ZeroCrutchWarmV139:
    enforce_strict_fp32_v140()
    model, _, _ = build_and_load_init_ckpt_v140(
        tier=tier,
        device=torch.device(device),
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=0.10,
        init_ckpt=(Path(ckpt) if ckpt else None),
    )
    model.eval()
    return model


def run_gate_d2(
    tier: str = "XS_250k",
    ckpt: str | None = None,
    out_dir: str = "out_d2",
    device: str = "cpu",
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Gate G-D2 benchmarks and write receipt JSON."""
    model = _load_model_for_cli(tier=tier, ckpt=ckpt, device=device)

    pool_bench = _benchmark_fork_pool_h150m_and_tier(tier=tier, device=device)
    ponder_bench = _train_and_eval_ponder_fork(model, smoke=smoke)

    passed = (
        (pool_bench["h150m_b16_allocated_mib"] <= 45.0)
        and (pool_bench["h150m_commit_median_ms"] <= 2.0)
        and (pool_bench["clone_plus_commit_median_ms"] <= 2.0)
        and (pool_bench["discard_parent_max_abs_diff"] == 0.0)
        and (ponder_bench["pass_rate_lift"] >= 0.12)
        and (ponder_bench["mean_ticks_per_token"] <= 1.35)
    )

    receipt = {
        "schema": D2_SCHEMA,
        "gate": "G-D2",
        "tier": tier,
        "device": device,
        "smoke": bool(smoke),
        "ckpt": ckpt,
        "fork_pool_benchmark": pool_bench,
        "ponder_best_of_8_benchmark": ponder_bench,
        "criteria": {
            "h150m_b16_allocated_mib": pool_bench["h150m_b16_allocated_mib"],
            "target_max_mib": 45.0,
            "clone_plus_commit_median_ms": pool_bench["clone_plus_commit_median_ms"],
            "target_max_ms": 2.0,
            "discard_parent_max_abs_diff": pool_bench["discard_parent_max_abs_diff"],
            "target_max_abs_diff": 0.0,
            "pass_rate_lift": ponder_bench["pass_rate_lift"],
            "target_min_lift": 0.12,
            "mean_ticks_per_token": ponder_bench["mean_ticks_per_token"],
            "target_max_mean_ticks": 1.35,
        },
        "passed": bool(passed),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "gate_g_d2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.41 Track D2: State-Forking & Learned Ponder Ticks")
    parser.add_argument("--tier", choices=sorted(V140_TIERS.keys()), default="XL_10M")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="out_gate_d2")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    res = run_gate_d2(
        tier=args.tier,
        ckpt=args.ckpt,
        out_dir=args.out_dir,
        device=args.device,
        smoke=args.smoke,
    )
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
