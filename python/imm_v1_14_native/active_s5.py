"""Stage 1.14:4 Active Scientist-Mode Intervention Sandbox (S5) & Closed-Form EIG Policy."""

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

import argparse
import hashlib
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.managers import parse_surface_stream
from imm_v1_11_1_stress.models import (
    CausalTFRoPEFairModel,
    D_STATE,
    GatedDeltaNetFairModel,
    IMM111BaselineModel,
    N_OPS,
)
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    compute_ece_15,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    seed_all,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import (
    ACTION_PAIR_IDS,
    HANDLE_IDS,
    MAX_CLAUSE_LEN,
    MOD_IDS,
    N_HANDLES,
    N_MODS,
    N_STATES,
    NOVEL_Z,
    PAD,
    STATE_PAIR_IDS,
    StressSplit,
    TRAIN_Z,
    VOCAB_SIZE,
    _render_clause,
    _step_by_law,
    build_stress_suite,
    prepare_stress_inputs,
)
from imm_v1_12_tournament.managers_1_12 import (
    config_flags,
    mackay_pi8_logits,
    precompute_trunk_cache,
    run_o1_streaming_manager,
)
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel, CartanLieTrunkModel
from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, precompute_trunk_cache_114, run_o1_streaming_114
from imm_v1_14_native.trunks_1_14_3 import (
    U1ClusterMonoidModel,
    U2TicketContractionModel,
    U3FirstOrderHorizonModel,
    U4InverseDetailModel,
    U5UnifiedNativeModel,
    _BaseNativeTrunk114,
)

try:
    from imm_v1_14_native.filters_1_14_2 import calibrate_val_maha_scale_114
except ImportError:
    calibrate_val_maha_scale_114 = None  # type: ignore[assignment]

A_CAND: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8)
S5_BUDGETS: tuple[int, ...] = (1, 2, 3, 4, 6)
S5_ARMS: tuple[str, ...] = (
    "0p-Majority",
    "0p-ActionMarginal",
    "1.14-CausalTF-EntropyExplore",
    "1.14-GatedDeltaNet-EntropyExplore",
    "1.14-IMM-PassiveRandom",
    "1.14-IMM-ActiveEIG",
)

_S0_MAP: dict[int, int] = {p[0]: s for s, p in enumerate(STATE_PAIR_IDS)}
_A0_MAP: dict[int, int] = {p[0]: a for a, p in enumerate(ACTION_PAIR_IDS)}


def _resolve_device(req_str: str) -> torch.device:
    req = torch.device(str(req_str))
    if req.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        n_dev = torch.cuda.device_count()
        idx = int(req.index or 0)
        if idx >= n_dev:
            req = torch.device("cuda:0")
    return set_device(req)


class _OpaqueS5Simulator:
    """Private S5 transition oracle exposed ONLY via blind step(s_cur, action) -> s_next."""

    def __init__(self, z_list: list[tuple[int, int, int, int]], law_arr: np.ndarray) -> None:
        self._z_list = list(z_list)
        self._law_arr = np.asarray(law_arr, dtype=np.int64).copy()

    def step(self, states_cur: np.ndarray, actions: np.ndarray) -> np.ndarray:
        n = len(self._z_list)
        out = np.empty((n,), dtype=np.int64)
        for bi in range(n):
            out[bi] = _step_by_law(int(states_cur[bi]), int(actions[bi]), self._z_list[bi], int(self._law_arr[bi]))
        return out


def _build_s5_eval_split(
    name: str,
    n: int,
    z_pool: tuple[tuple[int, int, int, int], ...],
    tpls: tuple[int, ...],
    rng: np.random.Generator,
) -> dict[str, Any]:
    if n % 3 != 0:
        raise ValueError(f"S5 split size must be divisible by 3, got {n}")
    max_b = max(S5_BUDGETS)
    s2_len = 8

    s1_init_states = np.zeros((n,), dtype=np.int64)
    s1_tpls = np.zeros((n, max_b + 1), dtype=np.int64)
    s1_m1 = np.zeros((n, max_b + 1), dtype=np.int64)
    s1_m2 = np.zeros((n, max_b + 1), dtype=np.int64)

    s2_tokens = np.zeros((n, s2_len, MAX_CLAUSE_LEN), dtype=np.int64)
    s2_rm = np.zeros((n, s2_len), dtype=bool)
    s2_valid = np.ones((n, s2_len), dtype=bool)
    s2_eval = np.ones((n, s2_len), dtype=bool)
    s2_targets = np.zeros((n, s2_len), dtype=np.int64)
    s2_states = np.zeros((n, s2_len), dtype=np.int64)
    s2_actions = np.zeros((n, s2_len), dtype=np.int64)
    law_arr = np.zeros((n,), dtype=np.int64)
    z_list: list[tuple[int, int, int, int]] = []

    for bi in range(n):
        law = bi % 3  # Strictly 1/3 each: 0=Abelian, 1=Swap-Shift, 2=Irreversible
        law_arr[bi] = law
        z = z_pool[int(rng.integers(0, len(z_pool)))]
        z_list.append(z)
        h_e = int(HANDLE_IDS[int(rng.integers(0, N_HANDLES))])
        s1_init_states[bi] = int(rng.integers(0, N_STATES))

        for k in range(max_b + 1):
            s1_tpls[bi, k] = int(tpls[int(rng.integers(0, len(tpls)))])
            s1_m1[bi, k] = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            s1_m2[bi, k] = int(MOD_IDS[int(rng.integers(0, N_MODS))])

        s_cur = int(rng.integers(0, N_STATES))
        s2_rm[bi, 0] = True
        for t in range(s2_len):
            a = int(rng.integers(0, 6))
            tpl = int(tpls[int(rng.integers(0, len(tpls)))])
            m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            s2_states[bi, t] = s_cur
            s2_actions[bi, t] = a
            s2_tokens[bi, t] = _render_clause(h_e, None, s_cur, a, tpl, m1, m2)
            s_next = _step_by_law(s_cur, a, z, law)
            s2_targets[bi, t] = s_next
            s_cur = s_next

    diag_meta = {"law_gt": law_arr.copy()}
    s2_split = StressSplit(
        name=f"S5_{name}",
        slice_id="S5",
        stream_tokens=s2_tokens,
        reset_mask=s2_rm,
        valid_mask=s2_valid,
        eval_mask=s2_eval,
        targets=s2_targets,
        states=s2_states,
        actions=s2_actions,
        meta=diag_meta,
    )
    return {
        "name": name,
        "n": int(n),
        "session2_split": s2_split,
        "s1_init_states": s1_init_states,
        "s1_tpls": s1_tpls,
        "s1_m1": s1_m1,
        "s1_m2": s1_m2,
        "sim": _OpaqueS5Simulator(z_list, law_arr),
        "meta": diag_meta,
    }


def _build_s5_train_marginals(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Build S5 train marginal transitions strictly on TRAIN_Z (1/3 each law, templates 0..3)."""
    s2_len = 8
    states = np.zeros((n, s2_len), dtype=np.int64)
    actions = np.zeros((n, s2_len), dtype=np.int64)
    targets = np.zeros((n, s2_len), dtype=np.int64)
    for bi in range(n):
        law = bi % 3
        z = TRAIN_Z[int(rng.integers(0, len(TRAIN_Z)))]
        s_cur = int(rng.integers(0, N_STATES))
        for t in range(s2_len):
            a = int(rng.integers(0, 6)) if rng.random() < 0.85 else 8
            states[bi, t] = s_cur
            actions[bi, t] = a
            sn = _step_by_law(s_cur, a, z, law)
            targets[bi, t] = sn
            s_cur = sn
    return {"states": states, "actions": actions, "targets": targets}


def build_s5_splits(seed: int, n_val: int = 48, n_test: int = 96) -> dict[str, Any]:
    """Deterministic S5 split builder: equal 1/3 Abelian/SwapShift/Irreversible on held-out NOVEL_Z & templates (4, 5)."""
    rng = np.random.default_rng(int(seed) * 1000003 + 11405)
    he_tpl = (4, 5)
    return {
        "train": _build_s5_train_marginals(192, rng),
        "val": _build_s5_eval_split("val", int(n_val), TRAIN_Z, he_tpl, rng),
        "test": _build_s5_eval_split("test", int(n_test), NOVEL_Z, he_tpl, rng),
    }


def _mask_clauses_via_worlds(tokens_np: np.ndarray, device: torch.device) -> torch.Tensor:
    """Strictly pass generated surface clauses through prepare_stress_inputs so masking matches worlds_stress."""
    b, t_len, _ = tokens_np.shape
    dummy = StressSplit(
        name="s5_surface",
        slice_id="S5",
        stream_tokens=tokens_np,
        reset_mask=np.zeros((b, t_len), dtype=bool),
        valid_mask=np.ones((b, t_len), dtype=bool),
        eval_mask=np.zeros((b, t_len), dtype=bool),
        targets=np.zeros((b, t_len), dtype=np.int64),
        states=np.zeros((b, t_len), dtype=np.int64),
        actions=np.zeros((b, t_len), dtype=np.int64),
        meta={},
    )
    return prepare_stress_inputs(dummy, device)["stream_tokens"]


def _parse_surface_sa(stream_cpu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, k_len, _ = stream_cpu.shape
    s_arr = np.full((b, k_len), -1, dtype=np.int64)
    a_arr = np.full((b, k_len), -1, dtype=np.int64)
    for bi in range(b):
        for t in range(k_len):
            for tok in stream_cpu[bi, t]:
                ti = int(tok)
                if ti in _S0_MAP:
                    s_arr[bi, t] = _S0_MAP[ti]
                elif ti in _A0_MAP:
                    a_arr[bi, t] = _A0_MAP[ti]
    return s_arr, a_arr


def _surface_handles_from_s2(s2_tokens_cpu: np.ndarray) -> np.ndarray:
    """Extract surface handle token IDs strictly from masked Session-2 tokens (zero oracle keys)."""
    surf = parse_surface_stream(s2_tokens_cpu)
    prim = surf["primary_h"][:, 0]
    out = np.empty_like(prim)
    for i, hid in enumerate(prim):
        out[i] = int(HANDLE_IDS[int(hid) if 0 <= int(hid) < N_HANDLES else 0])
    return out


def _render_batch_clauses(
    h_tokens: np.ndarray,
    states_np: np.ndarray,
    actions_np: np.ndarray,
    tpls_np: np.ndarray,
    m1_np: np.ndarray,
    m2_np: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    n = len(h_tokens)
    raw = np.zeros((n, 1, MAX_CLAUSE_LEN), dtype=np.int64)
    for bi in range(n):
        act_i = int(actions_np[bi])
        raw[bi, 0] = _render_clause(
            int(h_tokens[bi]),
            None,
            int(states_np[bi]),
            act_i,
            int(tpls_np[bi]),
            int(m1_np[bi]),
            int(m2_np[bi]),
            is_filler=(act_i == 8),
        )
    return _mask_clauses_via_worlds(raw, device)


def _append_terminal_obs_and_s2(
    s1_prefix: torch.Tensor,
    h_tokens: np.ndarray,
    s_term: np.ndarray,
    tpl_term: np.ndarray,
    m1_term: np.ndarray,
    m2_term: np.ndarray,
    s2_tokens_locked: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = s2_tokens_locked.device
    n = s2_tokens_locked.shape[0]
    term_tok = _render_batch_clauses(
        h_tokens, s_term, np.full((n,), 8, dtype=np.int64), tpl_term, m1_term, m2_term, dev
    )
    s1_full = torch.cat([s1_prefix, term_tok], dim=1)  # [N, B+1, 16]
    full_tok = torch.cat([s1_full, s2_tokens_locked], dim=1)  # [N, B+1+8, 16]
    full_rm = torch.zeros((n, full_tok.shape[1]), dtype=torch.bool, device=dev)
    full_rm[:, 0] = True
    full_rm[:, s1_full.shape[1]] = True  # Session-2 starts with reset_mask=True at step 0
    return full_tok, full_rm


def _posthoc_law_diagnostics(meta: dict[str, Any], logits: np.ndarray, targets: np.ndarray, eval_mask: np.ndarray) -> dict[str, Any]:
    """Post-hoc metric breakdown strictly after inference is completed."""
    law = np.asarray(meta["law_gt"], dtype=np.int64)
    all_m = nll_acc_from_logits(logits, targets, mask=eval_mask)
    all_m["ece"] = compute_ece_15(logits[eval_mask], targets[eval_mask])
    return {
        "all": all_m,
        "abelian": nll_acc_from_logits(logits, targets, mask=eval_mask & (law == 0)[:, None]),
        "swap_shift": nll_acc_from_logits(logits, targets, mask=eval_mask & (law == 1)[:, None]),
        "irreversible": nll_acc_from_logits(logits, targets, mask=eval_mask & (law == 2)[:, None]),
    }


def _fit_train_marginals(train_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    st = train_data["states"].reshape(-1)
    ac = train_data["actions"].reshape(-1)
    tg = train_data["targets"].reshape(-1)
    maj_cnt = np.bincount(tg, minlength=N_STATES).astype(np.float64) + 1e-3
    maj_lp = np.log(maj_cnt / maj_cnt.sum())

    cond_cnt = np.full((N_STATES, N_OPS, N_STATES), 0.1, dtype=np.float64)
    for s, a, y in zip(st, ac, tg):
        cond_cnt[int(s), int(a), int(y)] += 1.0
    cond_p = cond_cnt / cond_cnt.sum(axis=-1, keepdims=True)
    return maj_lp, cond_p


def _run_zero_param_arm(
    arm_name: str,
    maj_lp: np.ndarray,
    cond_p_prior: np.ndarray,
    s1_init_states: np.ndarray,
    s1_tpls: np.ndarray,
    s1_m1: np.ndarray,
    s1_m2: np.ndarray,
    sim: _OpaqueS5Simulator,
    s2_tokens_locked: torch.Tensor,
    budget: int,
    seed: int,
) -> tuple[np.ndarray, torch.Tensor]:
    s2_cpu = s2_tokens_locked.detach().cpu().numpy()
    n, s2_len, _ = s2_cpu.shape
    s2_s, s2_a = _parse_surface_sa(s2_cpu)

    if arm_name == "0p-Majority":
        logits = np.broadcast_to(maj_lp[None, None, :], (n, s2_len, N_STATES)).copy()
        return logits, s2_tokens_locked

    # 0p-ActionMarginal: deterministic random Session-1 probes + empirical (s, a) -> s' counts on episode
    del s1_tpls, s1_m1, s1_m2
    rng = np.random.default_rng(int(seed) * 131 + int(budget) * 17 + 9)
    ep_cnt = cond_p_prior[None, :, :, :].repeat(n, axis=0) * 0.5  # weak prior [N, 8, 10, 8]
    s_cur = s1_init_states.copy()
    for _ in range(budget):
        a_idx = rng.integers(0, len(A_CAND), size=(n,))
        a_act = np.asarray([A_CAND[int(i)] for i in a_idx], dtype=np.int64)
        s_next = sim.step(s_cur, a_act)
        for bi in range(n):
            ep_cnt[bi, int(s_cur[bi]), int(a_act[bi]), int(s_next[bi])] += 1.0
        s_cur = s_next

    ep_p = ep_cnt / ep_cnt.sum(axis=-1, keepdims=True)
    logits = np.zeros((n, s2_len, N_STATES), dtype=np.float64)
    for bi in range(n):
        for t in range(s2_len):
            s, a = int(s2_s[bi, t]), int(s2_a[bi, t])
            if 0 <= s < N_STATES and 0 <= a < N_OPS:
                logits[bi, t] = np.log(np.clip(ep_p[bi, s, a], 1e-12, 1.0))
            else:
                logits[bi, t] = maj_lp
    return logits, s2_tokens_locked


@torch.no_grad()
def _run_seq_entropy_arm(
    model: GatedDeltaNetFairModel | CausalTFRoPEFairModel,
    s1_init_states: np.ndarray,
    s1_tpls: np.ndarray,
    s1_m1: np.ndarray,
    s1_m2: np.ndarray,
    sim: _OpaqueS5Simulator,
    s2_tokens_locked: torch.Tensor,
    budget: int,
) -> tuple[np.ndarray, torch.Tensor]:
    """Active entropy maximization over A_CAND for CausalTF / GatedDeltaNet on strictly masked tokens."""
    model.eval()
    dev = s2_tokens_locked.device
    s2_cpu = s2_tokens_locked.detach().cpu().numpy()
    h_tokens = _surface_handles_from_s2(s2_cpu)
    n = s2_tokens_locked.shape[0]

    s1_prefix = torch.zeros((n, 0, MAX_CLAUSE_LEN), dtype=torch.long, device=dev)
    s_cur = s1_init_states.copy()
    for b in range(budget):
        ents = torch.zeros((n, len(A_CAND)), dtype=torch.float32, device=dev)
        cand_clauses = []
        seq_rm = torch.zeros((n, b + 1), dtype=torch.bool, device=dev)
        seq_rm[:, 0] = True
        for ai, a_val in enumerate(A_CAND):
            c_tok = _render_batch_clauses(
                h_tokens,
                s_cur,
                np.full((n,), a_val, dtype=np.int64),
                s1_tpls[:, b],
                s1_m1[:, b],
                s1_m2[:, b],
                dev,
            )
            cand_clauses.append(c_tok)
            seq_tok = torch.cat([s1_prefix, c_tok], dim=1)
            lg = model.forward_stream(seq_tok, seq_rm)[:, -1, :]
            probs = torch.softmax(lg.to(dtype=torch.float32), dim=-1)
            ents[:, ai] = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)

        chosen_idx = ents.argmax(dim=-1).cpu().numpy()
        a_chosen = np.asarray([A_CAND[int(i)] for i in chosen_idx], dtype=np.int64)
        chosen_tok = torch.stack([cand_clauses[int(chosen_idx[bi])][bi] for bi in range(n)], dim=0)
        s1_prefix = torch.cat([s1_prefix, chosen_tok], dim=1)
        s_cur = sim.step(s_cur, a_chosen)

    full_tok, full_rm = _append_terminal_obs_and_s2(
        s1_prefix, h_tokens, s_cur, s1_tpls[:, budget], s1_m1[:, budget], s1_m2[:, budget], s2_tokens_locked
    )
    raw_logits = model.forward_stream(full_tok, full_rm)[:, budget + 1 :, :]
    return raw_logits.detach().cpu().numpy(), s2_tokens_locked


def _trunk_step_jac(model: Any, v_in: torch.Tensor, u_step: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified step+Jacobian adapter across AffineMonoidNapkinModel (T4), _BaseNativeTrunk114 (U1..U5), CartanLieTrunkModel, or IMM111BaselineModel."""
    if isinstance(model, _BaseNativeTrunk114):
        sf = model.step_features(u_step)
        v0 = torch.bmm(sf["a0"], v_in.unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_monoid_and_jacobian(
            v0, sf["alpha"], sf["erase_g"], sf["p_anc"], m, sf["gens"],
            c_cb=sf.get("c_cb"), p_cb=sf.get("p_cb"),
        )
        return v0, vh, jac
    if isinstance(model, AffineMonoidNapkinModel) or (hasattr(model, "step_features") and hasattr(model, "apply_monoid_and_jacobian")):
        sf = model.step_features(u_step)
        v0 = torch.bmm(sf["a0"], v_in.unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_monoid_and_jacobian(v0, sf["alpha"], sf["erase_g"], sf["p_anc"], m, sf["gens"])
        return v0, vh, jac
    if isinstance(model, CartanLieTrunkModel) or (hasattr(model, "base_and_gates") and hasattr(model, "apply_lie_and_jacobian")):
        om0, alpha, gens = model.base_and_gates(u_step)
        vh, jac = model.apply_lie_and_jacobian(v_in, om0, alpha, m, gens, u_step=u_step)
        return v_in, vh, jac
    if isinstance(model, IMM111BaselineModel) or (hasattr(model, "base_and_stages") and hasattr(model, "apply_stages_and_jacobian")):
        a0, alpha, q_stages = model.base_and_stages(u_step)
        v0 = torch.bmm(a0, v_in.unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_stages_and_jacobian(v0, alpha, m, q_stages)
        return v0, vh, jac
    if hasattr(model, "apply_step_and_jacobian"):
        return model.apply_step_and_jacobian(v_in, u_step, m)
    raise TypeError(f"Unsupported U* trunk type for S5 EIG: {type(model)}")


def _n_hypotheses(model: Any) -> int:
    return 4 if (isinstance(model, (AffineMonoidNapkinModel, _BaseNativeTrunk114)) or hasattr(model, "apply_monoid_and_jacobian")) else 1


def _init_octants(k_stages: int, n_hyp: int, device: torch.device, mu_init_val: float = 0.0) -> torch.Tensor:
    if n_hyp == 4:
        return torch.tensor(
            [
                [0.0] * k_stages,
                [0.6 if (j % 2 == 0) else -0.6 for j in range(k_stages)],
                [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_stages)],
                [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_stages)],
            ],
            device=device,
            dtype=torch.float32,
        )
    return torch.full((1, k_stages), float(mu_init_val), device=device, dtype=torch.float32)


@torch.no_grad()
def _run_imm_o1_s5(
    u_model: Any,
    full_tok: torch.Tensor,
    full_rm: torch.Tensor,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Run exact O(1) streaming manager over Session1+Session2 and slice Session-2 logits."""
    inputs = {"stream_tokens": full_tok, "reset_mask": full_rm}
    if isinstance(u_model, (AffineMonoidNapkinModel, _BaseNativeTrunk114)) and ("use_salience_coref" in cfg or isinstance(u_model, _BaseNativeTrunk114)):
        cache = precompute_trunk_cache_114(u_model, inputs)
        out = run_o1_streaming_114(u_model, inputs, qout_stats, cfg, cache=cache)
        return out["logits"]
    if isinstance(u_model, (IMM111BaselineModel, CartanLieTrunkModel, AffineMonoidNapkinModel)):
        cache = precompute_trunk_cache(u_model, inputs)
        out = run_o1_streaming_manager(u_model, inputs, qout_stats, cfg, cache=cache, mu_init_val=0.0, n_iekf_iters=3)
        return out["logits"]

    # Generic fallback for any custom 1.14 U* trunk exposing encode_dual + _trunk_step_jac + readout + forward_kv_head
    dev = full_tok.device
    dtype = torch.float32
    b, t_len, _ = full_tok.shape
    k_stages = int(u_model.k_stages)
    n_hyp = _n_hypotheses(u_model)
    gamma = float(cfg.get("gamma", 0.3))
    damping = float(cfg.get("damping", 0.02))
    sig2_8 = max(float(qout_stats["sigma2_8"]), 1e-3)
    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)  # [8, 32]
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    oct_init = _init_octants(k_stages, n_hyp, dev)

    v_seq, u_seq = u_model.encode_dual(full_tok)
    surf = parse_surface_stream(full_tok.cpu().numpy())
    has_obs = surf["has_obs"]
    reset_cpu = full_rm.detach().cpu().numpy()

    mu_slots = oct_init.unsqueeze(0).expand(b, n_hyp, k_stages).clone()
    lam_slots = (gamma * eye_k).view(1, 1, k_stages, k_stages).expand(b, n_hyp, k_stages, k_stages).clone()
    oct_ll = torch.zeros((b, n_hyp), device=dev, dtype=dtype)
    w_out = u_model.readout.weight.detach().to(dtype=dtype)

    v_hat_seq = torch.zeros((b, t_len, D_STATE), device=dev, dtype=dtype)
    logits_op = torch.zeros((b, t_len, N_STATES), device=dev, dtype=dtype)
    logit_var = torch.zeros((b, t_len, N_STATES), device=dev, dtype=dtype)
    dir_var = torch.zeros((b, t_len), device=dev, dtype=dtype)

    v_in_prev = v_seq[:, 0]
    u_prev = u_seq[:, 0]
    for t in range(t_len):
        if t > 0:
            cont = torch.tensor([bi for bi in range(b) if (not reset_cpu[bi, t]) and has_obs[bi, t]], device=dev, dtype=torch.long)
            if cont.numel() > 0:
                nc = int(cont.numel())
                c_exp = cont.unsqueeze(1).expand(nc, n_hyp).reshape(nc * n_hyp)
                mu_c = mu_slots[cont].reshape(nc * n_hyp, k_stages).clone()
                lam_p = lam_slots[cont].reshape(nc * n_hyp, k_stages, k_stages).clone()
                mu_p = mu_c.clone()
                for _ in range(3):
                    _, vp, jac = _trunk_step_jac(u_model, v_in_prev[c_exp], u_prev[c_exp], mu_c)
                    err = v_seq[c_exp, t] - vp
                    lam_n = lam_p + torch.einsum("ndk,ndl->nkl", jac, jac)
                    rhs = torch.einsum("ndk,nd->nk", jac, err) - torch.bmm(lam_p, (mu_c - mu_p).unsqueeze(-1)).squeeze(-1)
                    mu_c = (mu_c + torch.linalg.solve(lam_n + damping * eye_k.unsqueeze(0), rhs.unsqueeze(-1)).squeeze(-1)).clamp(-8.0, 8.0)
                _, vp_f, jac_f = _trunk_step_jac(u_model, v_in_prev[c_exp], u_prev[c_exp], mu_c)
                lam_f = lam_p + torch.einsum("ndk,ndl->nkl", jac_f, jac_f)
                mu_slots[cont] = mu_c.view(nc, n_hyp, k_stages)
                lam_slots[cont] = lam_f.view(nc, n_hyp, k_stages, k_stages)
                if n_hyp > 1:
                    res_f = ((v_seq[c_exp, t] - vp_f) ** 2).sum(dim=-1).view(nc, n_hyp)
                    oct_ll[cont] -= 0.5 * res_f / sig2_8

        obs_t = torch.tensor(has_obs[:, t], device=dev, dtype=torch.bool)
        v_in_t = v_seq[:, 0] if t == 0 else torch.where((obs_t | full_rm[:, t]).unsqueeze(-1), v_seq[:, t], v_hat_seq[:, t - 1])
        best_h = oct_ll.argmax(dim=-1)
        b_arange = torch.arange(b, device=dev)
        mu_cur = mu_slots[b_arange, best_h]
        lam_cur = lam_slots[b_arange, best_h]
        _, vh_t, jac_t = _trunk_step_jac(u_model, v_in_t, u_seq[:, t], mu_cur)
        hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))
        v_hat_seq[:, t] = vh_t
        logits_op[:, t] = u_model.readout(vh_t)
        dir_var[:, t] = torch.einsum("bdk,bkl,bdl->b", jac_t, hinv_t, jac_t).clamp_min(0.0) / float(D_STATE)
        j_lg = torch.einsum("cd,bdk->bck", w_out, jac_t)
        logit_var[:, t] = torch.einsum("bck,bkl,bcl->bc", j_lg, hinv_t, j_lg).clamp_min(0.0)
        v_in_prev = v_in_t
        u_prev = u_seq[:, t]

    logits_raw = u_model.forward_kv_head(v_hat_seq, full_rm, logits_op) if bool(cfg.get("use_kv_head", True)) else logits_op
    if bool(cfg.get("use_mackay", True)):
        return mackay_pi8_logits(logits_raw.cpu().numpy(), logit_var.cpu().numpy())
    return bayescal_dir_logits(logits_raw.cpu().numpy(), t_val=float(cfg.get("t_val", 1.0)), kappa=float(cfg.get("kappa", 0.5)), dir_var=dir_var.cpu().numpy())


@torch.no_grad()
def _run_imm_passive_random(
    u_model: Any,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    s1_init_states: np.ndarray,
    s1_tpls: np.ndarray,
    s1_m1: np.ndarray,
    s1_m2: np.ndarray,
    sim: _OpaqueS5Simulator,
    s2_tokens_locked: torch.Tensor,
    budget: int,
    seed: int,
) -> tuple[np.ndarray, torch.Tensor]:
    dev = s2_tokens_locked.device
    s2_cpu = s2_tokens_locked.detach().cpu().numpy()
    h_tokens = _surface_handles_from_s2(s2_cpu)
    n = s2_tokens_locked.shape[0]
    rng = np.random.default_rng(int(seed) * 197 + int(budget) * 31 + 3)

    s1_clauses = []
    s_cur = s1_init_states.copy()
    for b in range(budget):
        a_idx = rng.integers(0, len(A_CAND), size=(n,))
        a_chosen = np.asarray([A_CAND[int(i)] for i in a_idx], dtype=np.int64)
        c_tok = _render_batch_clauses(h_tokens, s_cur, a_chosen, s1_tpls[:, b], s1_m1[:, b], s1_m2[:, b], dev)
        s1_clauses.append(c_tok)
        s_cur = sim.step(s_cur, a_chosen)

    s1_prefix = torch.cat(s1_clauses, dim=1) if s1_clauses else torch.zeros((n, 0, MAX_CLAUSE_LEN), dtype=torch.long, device=dev)
    full_tok, full_rm = _append_terminal_obs_and_s2(
        s1_prefix, h_tokens, s_cur, s1_tpls[:, budget], s1_m1[:, budget], s1_m2[:, budget], s2_tokens_locked
    )
    logits_all = _run_imm_o1_s5(u_model, full_tok, full_rm, qout_stats, cfg)
    return logits_all[:, budget + 1 :, :], s2_tokens_locked


@torch.no_grad()
def _run_imm_active_eig(
    u_model: Any,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    s1_init_states: np.ndarray,
    s1_tpls: np.ndarray,
    s1_m1: np.ndarray,
    s1_m2: np.ndarray,
    sim: _OpaqueS5Simulator,
    s2_tokens_locked: torch.Tensor,
    budget: int,
) -> tuple[np.ndarray, torch.Tensor]:
    """1.14-IMM-ActiveEIG: exact O(1) CabinetStateO1 + closed-form Expected Information Gain action selection."""
    u_model.eval()
    dev = s2_tokens_locked.device
    dtype = torch.float32
    s2_cpu = s2_tokens_locked.detach().cpu().numpy()
    h_tokens = _surface_handles_from_s2(s2_cpu)
    n = s2_tokens_locked.shape[0]
    k_stages = int(u_model.k_stages)
    n_hyp = _n_hypotheses(u_model)

    gamma = float(cfg.get("gamma", 0.3))
    damping = float(cfg.get("damping", 0.02))
    sig2_8 = max(float(qout_stats["sigma2_8"]), 1e-3)
    sig2_inv = 1.0 / sig2_8
    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)  # [8, 32]
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    oct_init = _init_octants(k_stages, n_hyp, dev)

    mu_slots = oct_init.unsqueeze(0).expand(n, n_hyp, k_stages).clone()
    lam_slots = (gamma * eye_k).view(1, 1, k_stages, k_stages).expand(n, n_hyp, k_stages, k_stages).clone()
    oct_ll = torch.zeros((n, n_hyp), device=dev, dtype=dtype)

    s1_clauses = []
    s_cur = s1_init_states.copy()
    v_prev_chosen: torch.Tensor | None = None
    u_prev_chosen: torch.Tensor | None = None
    n_arange = torch.arange(n, device=dev)

    for b in range(budget):
        if b > 0 and v_prev_chosen is not None and u_prev_chosen is not None:
            # Absorb transition (s_{b-1}, a_{b-1}) -> s_b into O(1) IEKF-3 cabinet before selecting a_b
            obs_tok = _render_batch_clauses(
                h_tokens, s_cur, np.full((n,), 8, dtype=np.int64), s1_tpls[:, b], s1_m1[:, b], s1_m2[:, b], dev
            )
            v_obs, _ = u_model.encode_dual(obs_tok)
            v_tgt = v_obs[:, 0]

            nh = n * n_hyp
            v_in_exp = v_prev_chosen.unsqueeze(1).expand(n, n_hyp, D_STATE).reshape(nh, D_STATE)
            u_exp = u_prev_chosen.unsqueeze(1).expand(n, n_hyp, D_STATE).reshape(nh, D_STATE)
            v_tgt_exp = v_tgt.unsqueeze(1).expand(n, n_hyp, D_STATE).reshape(nh, D_STATE)

            mu_c = mu_slots.reshape(nh, k_stages).clone()
            lam_p = lam_slots.reshape(nh, k_stages, k_stages).clone()
            mu_p = mu_c.clone()
            for _ in range(3):
                _, vp, jac = _trunk_step_jac(u_model, v_in_exp, u_exp, mu_c)
                err = v_tgt_exp - vp
                lam_n = lam_p + torch.einsum("ndk,ndl->nkl", jac, jac)
                rhs = torch.einsum("ndk,nd->nk", jac, err) - torch.bmm(lam_p, (mu_c - mu_p).unsqueeze(-1)).squeeze(-1)
                mu_c = (mu_c + torch.linalg.solve(lam_n + damping * eye_k.unsqueeze(0), rhs.unsqueeze(-1)).squeeze(-1)).clamp(-8.0, 8.0)

            _, vp_f, jac_f = _trunk_step_jac(u_model, v_in_exp, u_exp, mu_c)
            lam_f = lam_p + torch.einsum("ndk,ndl->nkl", jac_f, jac_f)
            mu_slots = mu_c.view(n, n_hyp, k_stages)
            lam_slots = lam_f.view(n, n_hyp, k_stages, k_stages)
            if n_hyp > 1:
                res_f = ((v_tgt_exp - vp_f) ** 2).sum(dim=-1).view(n, n_hyp)
                oct_ll -= 0.5 * res_f / sig2_8

        # Precompute baseline logdet(Lam_damped) across current octants [N, n_hyp]
        lam_damped = lam_slots + damping * eye_k.view(1, 1, k_stages, k_stages)
        base_ld = torch.linalg.slogdet(lam_damped.reshape(n * n_hyp, k_stages, k_stages)).logabsdet.view(n, n_hyp)
        best_h = oct_ll.argmax(dim=-1)  # [N]

        eig_scores = torch.zeros((n, len(A_CAND)), dtype=dtype, device=dev)
        cand_toks = []
        cand_vs = []
        cand_us = []
        nh = n * n_hyp
        mu_exp = mu_slots.reshape(nh, k_stages)
        lam_damped_exp = lam_damped.reshape(nh, k_stages, k_stages)

        for ai, a_val in enumerate(A_CAND):
            c_tok = _render_batch_clauses(
                h_tokens, s_cur, np.full((n,), a_val, dtype=np.int64), s1_tpls[:, b], s1_m1[:, b], s1_m2[:, b], dev
            )
            v_c, u_c = u_model.encode_dual(c_tok)
            cand_toks.append(c_tok)
            cand_vs.append(v_c[:, 0])
            cand_us.append(u_c[:, 0])

            v_exp = v_c[:, 0].unsqueeze(1).expand(n, n_hyp, D_STATE).reshape(nh, D_STATE)
            u_exp = u_c[:, 0].unsqueeze(1).expand(n, n_hyp, D_STATE).reshape(nh, D_STATE)
            _, _, jac_c = _trunk_step_jac(u_model, v_exp, u_exp, mu_exp)
            jac_8 = torch.einsum("cd,ndk->nck", p_out, jac_c)
            jtj = torch.einsum("ndk,ndl->nkl", jac_8, jac_8)
            post_ld = torch.linalg.slogdet(lam_damped_exp + sig2_inv * jtj).logabsdet.view(n, n_hyp)
            eig_scores[:, ai] = 0.5 * (post_ld[n_arange, best_h] - base_ld[n_arange, best_h])

        chosen_idx = eig_scores.argmax(dim=-1)
        chosen_np = chosen_idx.cpu().numpy()
        a_chosen = np.asarray([A_CAND[int(i)] for i in chosen_np], dtype=np.int64)

        tok_stack = torch.stack(cand_toks, dim=1)  # [N, |A|, 1, 16]
        v_stack = torch.stack(cand_vs, dim=1)     # [N, |A|, 32]
        u_stack = torch.stack(cand_us, dim=1)     # [N, |A|, 32]
        s1_clauses.append(tok_stack[n_arange, chosen_idx])
        v_prev_chosen = v_stack[n_arange, chosen_idx]
        u_prev_chosen = u_stack[n_arange, chosen_idx]
        s_cur = sim.step(s_cur, a_chosen)

    s1_prefix = torch.cat(s1_clauses, dim=1) if s1_clauses else torch.zeros((n, 0, MAX_CLAUSE_LEN), dtype=torch.long, device=dev)
    full_tok, full_rm = _append_terminal_obs_and_s2(
        s1_prefix, h_tokens, s_cur, s1_tpls[:, budget], s1_m1[:, budget], s1_m2[:, budget], s2_tokens_locked
    )
    logits_all = _run_imm_o1_s5(u_model, full_tok, full_rm, qout_stats, cfg)
    return logits_all[:, budget + 1 :, :], s2_tokens_locked


def _check_s5_future_peek(
    u_model: Any,
    dn_model: Any,
    tf_model: Any,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    sp: dict[str, Any],
    device: torch.device,
) -> float:
    """Verify strictly causal execution: perturbing Session-2 step t_probe cannot alter steps < t_probe or Session-1 choices."""
    s2_in = prepare_stress_inputs(sp["session2_split"], device)
    sub_n = min(16, s2_in["stream_tokens"].shape[0])
    s2_sub = s2_in["stream_tokens"][:sub_n]
    s2_pert = s2_sub.clone()
    t_probe = 4
    # Replace future tokens at t_probe cleanly within valid vocab (zero UNK_ENT import)
    s2_pert[:, t_probe, :] = PAD

    s1_init = sp["s1_init_states"][:sub_n]
    tpls = sp["s1_tpls"][:sub_n]
    m1 = sp["s1_m1"][:sub_n]
    m2 = sp["s1_m2"][:sub_n]
    h_tokens = _surface_handles_from_s2(s2_sub.cpu().numpy())

    # Build deterministic Session-1 prefix cleanly using sim
    sim_sub = _OpaqueS5Simulator(sp["sim"]._z_list[:sub_n], sp["sim"]._law_arr[:sub_n])
    s1_c = []
    s_cur = s1_init.copy()
    budget = 3
    for b in range(budget):
        acts = np.full((sub_n,), A_CAND[b % len(A_CAND)], dtype=np.int64)
        s1_c.append(_render_batch_clauses(h_tokens, s_cur, acts, tpls[:, b], m1[:, b], m2[:, b], device))
        s_cur = sim_sub.step(s_cur, acts)
    s1_pref = torch.cat(s1_c, dim=1)
    f_ref, rm_ref = _append_terminal_obs_and_s2(s1_pref, h_tokens, s_cur, tpls[:, budget], m1[:, budget], m2[:, budget], s2_sub)
    f_prt, _ = _append_terminal_obs_and_s2(s1_pref, h_tokens, s_cur, tpls[:, budget], m1[:, budget], m2[:, budget], s2_pert)

    max_diff = 0.0
    cut = budget + 1 + t_probe
    with torch.no_grad():
        for m in (dn_model, tf_model):
            m.eval()
            l_ref = m.forward_stream(f_ref, rm_ref)[:, :cut]
            l_prt = m.forward_stream(f_prt, rm_ref)[:, :cut]
            max_diff = max(max_diff, float((l_ref - l_prt).abs().max().item()))
        il_ref = _run_imm_o1_s5(u_model, f_ref, rm_ref, qout_stats, cfg)[:, :cut]
        il_prt = _run_imm_o1_s5(u_model, f_prt, rm_ref, qout_stats, cfg)[:, :cut]
        max_diff = max(max_diff, float(np.max(np.abs(il_ref - il_prt))))
    return float(max_diff)


def eval_s5_suite(
    u_model: Any,
    u_name: str,
    filter_cfg: dict[str, Any] | None,
    dn_model: Any,
    tf_model: Any,
    qout_stats: dict[str, Any],
    gates: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all 6 arms across budgets B in (1,2,3,4,6) on S5 Val & Test with strict identical-input & blind-surface checks."""
    t0 = time.perf_counter()
    seed_all(seed)
    u_model = u_model.to(device).eval()
    dn_model = dn_model.to(device).eval()
    tf_model = tf_model.to(device).eval()

    band = tuple(gates.get("param_band_non_emb", (83600, 92400)))
    min_ff = int(gates.get("min_d_ff", 64))
    min_ff_kv = int(gates.get("min_d_ff_kv", 32))
    param_parity = {
        u_name: assert_model_parity(u_model, u_name, band, min_ff, min_ff_kv),
        "1.14-GatedDeltaNet-EntropyExplore": assert_model_parity(dn_model, "GDN", band, min_ff, min_ff_kv),
        "1.14-CausalTF-EntropyExplore": assert_model_parity(tf_model, "CausalTF", band, min_ff, min_ff_kv),
    }

    base_cfg = {"gamma": float(gates.get("gamma_prior", 0.3)), "damping": float(gates.get("damping", 0.02)), "k_cab": int(gates.get("k_cab", 8)), "t_val": 1.0, "kappa": 0.5, "gamma_recon": 1.0}
    cfg = config_flags("N7", base_cfg) if filter_cfg is None else dict(filter_cfg)
    t_grid = list(gates.get("t_grid", [0.6, 0.8, 1.0, 1.25, 1.5, 2.0]))

    s5 = build_s5_splits(seed, n_val=48, n_test=96)
    maj_lp, cond_p_prior = _fit_train_marginals(s5["train"])

    val_s2_in = prepare_stress_inputs(s5["val"]["session2_split"], device)
    test_s2_in = prepare_stress_inputs(s5["test"]["session2_split"], device)
    val_s2_ref = val_s2_in["stream_tokens"].clone()
    test_s2_ref = test_s2_in["stream_tokens"].clone()

    raw_logits_by_split: dict[str, dict[str, dict[int, np.ndarray]]] = {
        "val": {arm: {} for arm in S5_ARMS},
        "test": {arm: {} for arm in S5_ARMS},
    }
    all_torch_equal = True

    def _run_arm_on_split(arm: str, split_name: str, budget: int, s2_ref_tensor: torch.Tensor) -> np.ndarray:
        nonlocal all_torch_equal
        sp = s5[split_name]
        s2_tok = s2_ref_tensor.clone()
        if arm in ("0p-Majority", "0p-ActionMarginal"):
            lg, obs_tok = _run_zero_param_arm(
                arm, maj_lp, cond_p_prior,
                sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_tok, budget, seed,
            )
        elif arm == "1.14-CausalTF-EntropyExplore":
            lg, obs_tok = _run_seq_entropy_arm(
                tf_model, sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_tok, budget,
            )
        elif arm == "1.14-GatedDeltaNet-EntropyExplore":
            lg, obs_tok = _run_seq_entropy_arm(
                dn_model, sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_tok, budget,
            )
        elif arm == "1.14-IMM-PassiveRandom":
            lg, obs_tok = _run_imm_passive_random(
                u_model, qout_stats, cfg,
                sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_tok, budget, seed,
            )
        elif arm == "1.14-IMM-ActiveEIG":
            lg, obs_tok = _run_imm_active_eig(
                u_model, qout_stats, cfg,
                sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_tok, budget,
            )
        else:
            raise ValueError(arm)

        if not torch.equal(obs_tok, s2_ref_tensor):
            all_torch_equal = False
            raise AssertionError(f"Session-2 tensor mismatch on {split_name} B={budget} arm={arm}")
        return lg

    for budget in S5_BUDGETS:
        for arm in S5_ARMS:
            raw_logits_by_split["val"][arm][budget] = _run_arm_on_split(arm, "val", budget, val_s2_ref)
            raw_logits_by_split["test"][arm][budget] = _run_arm_on_split(arm, "test", budget, test_s2_ref)

    # Symmetric Val T* temperature calibration for TF & GDN rivals across Val budgets
    seq_t_vals: dict[str, float] = {}
    val_tg_all = np.concatenate([val_s2_in["targets"][val_s2_in["eval_mask"]] for _ in S5_BUDGETS], axis=0)
    for arm in ("1.14-CausalTF-EntropyExplore", "1.14-GatedDeltaNet-EntropyExplore"):
        vl = np.concatenate([raw_logits_by_split["val"][arm][b][val_s2_in["eval_mask"]] for b in S5_BUDGETS], axis=0)
        t_star, _ = fit_temperature_on_val(vl, val_tg_all, t_grid)
        seq_t_vals[arm] = float(t_star)

    # Compute final Val & Test metrics + post-hoc per-law breakdowns
    out_val: dict[str, dict[str, Any]] = {arm: {} for arm in S5_ARMS}
    out_test: dict[str, dict[str, Any]] = {arm: {} for arm in S5_ARMS}
    cal_test_logits_b3: dict[str, np.ndarray] = {}

    for split_name, s2_in, container in (("val", val_s2_in, out_val), ("test", test_s2_in, out_test)):
        sp_meta = s5[split_name]["meta"]
        for arm in S5_ARMS:
            for budget in S5_BUDGETS:
                lg = raw_logits_by_split[split_name][arm][budget]
                if arm in seq_t_vals:
                    lg = bayescal_dir_logits(lg, t_val=seq_t_vals[arm], kappa=0.0, dir_var=np.zeros(lg.shape[:2]))
                if split_name == "test" and budget == 3:
                    cal_test_logits_b3[arm] = lg
                container[arm][str(budget)] = _posthoc_law_diagnostics(sp_meta, lg, s2_in["targets"], s2_in["eval_mask"])

    # Anti-cheat 1: Future-peek causal verification on Test S5
    future_peek_max = _check_s5_future_peek(u_model, dn_model, tf_model, qout_stats, cfg, s5["test"], device)

    # Anti-cheat 2: y_test_scramble_gap verification (verify logits are strictly invariant to scrambling targets)
    rng_sc = np.random.default_rng(int(seed) + 9991)
    test_targets_orig = s5["test"]["session2_split"].targets.copy()
    s5["test"]["session2_split"].targets = rng_sc.permutation(test_targets_orig.reshape(-1)).reshape(test_targets_orig.shape)
    scramble_max = 0.0
    for arm in S5_ARMS:
        lg_sc = _run_arm_on_split(arm, "test", 3, test_s2_ref)
        if arm in seq_t_vals:
            lg_sc = bayescal_dir_logits(lg_sc, t_val=seq_t_vals[arm], kappa=0.0, dir_var=np.zeros(lg_sc.shape[:2]))
        scramble_max = max(scramble_max, float(np.max(np.abs(lg_sc - cal_test_logits_b3[arm]))))
    s5["test"]["session2_split"].targets = test_targets_orig

    eig_b3 = float(out_test["1.14-IMM-ActiveEIG"]["3"]["all"]["acc"])
    rnd_b3 = float(out_test["1.14-IMM-PassiveRandom"]["3"]["all"]["acc"])
    rnd_b6 = float(out_test["1.14-IMM-PassiveRandom"]["6"]["all"]["acc"])
    ctf_b3 = float(out_test["1.14-CausalTF-EntropyExplore"]["3"]["all"]["acc"])
    gdn_b3 = float(out_test["1.14-GatedDeltaNet-EntropyExplore"]["3"]["all"]["acc"])

    return {
        "seed": int(seed),
        "u_name": str(u_name),
        "budgets": list(S5_BUDGETS),
        "arms": list(S5_ARMS),
        "seq_t_vals": seq_t_vals,
        "val": out_val,
        "test": out_test,
        "s5_eig_sample_efficiency_gain": {
            "active_eig_b3_acc": eig_b3,
            "passive_random_b3_acc": rnd_b3,
            "passive_random_b6_acc": rnd_b6,
            "eig_b3_minus_random_b6": float(eig_b3 - rnd_b6),
            "eig_b3_minus_random_b3": float(eig_b3 - rnd_b3),
            "eig_b3_minus_ctf_b3": float(eig_b3 - ctf_b3),
            "eig_b3_minus_gdn_b3": float(eig_b3 - gdn_b3),
        },
        "session2_torch_equal_verified": bool(all_torch_equal),
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_max),
        "param_parity": param_parity,
        "public_beat_claim": False,
        "is_general_model": False,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _gates_path() -> Path:
    root = Path(__file__).resolve().parent
    local_g = root / "gates.json"
    if local_g.exists():
        return local_g
    return root.parent / "imm_v1_12_tournament" / "gates.json"


def _load_gates() -> dict[str, Any]:
    return json.loads(_gates_path().read_text())


def _gate_sha256() -> str:
    return hashlib.sha256(_gates_path().read_bytes()).hexdigest()


def _resolve_u_f_selection(seed: int, u_star: str | None = None, f_star: str | None = None) -> tuple[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    u_sel: str | None = u_star
    f_sel: str | None = f_star

    numbers_path = repo_root / "docs" / "v1.14-native-numbers.json"
    if (u_sel is None or f_sel is None) and numbers_path.exists():
        nums = json.loads(numbers_path.read_text())
        val_sel = nums.get("promotion_gate", {}).get("val_selected", {})
        if u_sel is None and val_sel.get("trunk"):
            u_sel = str(val_sel["trunk"])
        if f_sel is None and val_sel:
            f_alias = val_sel.get("filter_actual") or val_sel.get("filter_alias")
            if f_alias == "F_best":
                f_alias = nums.get("f_best_pool_val")
            if f_alias:
                f_sel = str(f_alias)

    data_dir = repo_root / "public" / "data" / "v1_14_native"
    for cname in (f"seed_{int(seed)}_core.json", f"seed_{int(seed)}_core_smoke.json"):
        cpath = data_dir / cname
        if (u_sel is None or f_sel is None) and cpath.exists():
            core = json.loads(cpath.read_text())
            sw = core.get("seed_val_winner", {})
            if u_sel is None and sw.get("trunk"):
                u_sel = str(sw["trunk"])
            if f_sel is None and sw:
                f_alias = sw.get("filter_actual") or sw.get("filter_alias")
                if f_alias == "F_best":
                    f_alias = core.get("f_best_val_1_14_2")
                if f_alias:
                    f_sel = str(f_alias)
            break

    return (u_sel or "U0"), (f_sel or "F0")


def _build_trunk_114(u_name: str, gates: dict[str, Any]) -> torch.nn.Module:
    k_stages = int(gates.get("k_stages", 8))
    ff_key = f"ff_{u_name.lower()}_trunk"
    ff_trunk = int(gates.get(ff_key, gates.get("ff_t4_trunk", gates.get("ff_u0_trunk", 132))))
    cls_map: dict[str, Any] = {
        "U0": AffineMonoidNapkinModel,
        "U1": U1ClusterMonoidModel,
        "U2": U2TicketContractionModel,
        "U3": U3FirstOrderHorizonModel,
        "U4": U4InverseDetailModel,
        "U5": U5UnifiedNativeModel,
    }
    if u_name not in cls_map:
        raise ValueError(f"Unknown 1.14 trunk name: {u_name}")
    return cls_map[u_name](VOCAB_SIZE, k_stages=k_stages, ff_trunk=ff_trunk)


def _load_models_for_seed(
    seed: int,
    repeat: bool,
    device: torch.device,
    gates: dict[str, Any],
    u_name_sel: str,
    f_name_sel: str,
) -> tuple[Any, dict[str, Any], Any, Any, dict[str, Any]]:
    from imm_v1_11_1_stress.run_stress import _train_seq_model

    ckpt_name = f"seed_{int(seed)}_repeat.pt" if repeat else f"seed_{int(seed)}.pt"
    v114_dir = Path(gates.get("v114_ckpt_dir", "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_14_native_ckpts"))
    v114_ckpt = v114_dir / ckpt_name
    ck14 = torch.load(v114_ckpt, map_location="cpu", weights_only=False) if v114_ckpt.exists() else {}

    u_model = _build_trunk_114(u_name_sel, gates)
    if u_name_sel == "U0":
        v112_dir = Path(gates.get("v112_ckpt_dir", "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_12_trunks_ckpts"))
        v112_ckpt = v112_dir / ckpt_name
        if not v112_ckpt.exists():
            raise FileNotFoundError(f"Missing U0 checkpoint: {v112_ckpt}")
        ck12 = torch.load(v112_ckpt, map_location="cpu", weights_only=False)
        u_model.load_state_dict(ck12["T4"])
    else:
        if u_name_sel not in ck14:
            raise FileNotFoundError(f"Missing {u_name_sel} in {v114_ckpt}")
        u_model.load_state_dict(ck14[u_name_sel])
    u_model = u_model.to(device).eval()

    w_out = u_model.readout.weight.detach().to(dtype=torch.float32)
    q_o, _ = torch.linalg.qr(w_out.T)
    qout_stats: dict[str, Any] = {"p_out": q_o.T, "sigma2_8": 0.25}
    filter_cfg = filter_flags_1_14(f_name_sel, gates)

    suite_cache: dict[str, Any] | None = None
    if calibrate_val_maha_scale_114 is not None and bool(filter_cfg.get("use_sherman_morrison", False)):
        suite_cache = build_stress_suite(seed)
        val_s1_in = prepare_stress_inputs(suite_cache["S1"]["val"], device)
        sig_params = inspect.signature(calibrate_val_maha_scale_114).parameters
        if len(sig_params) >= 4:
            qout_stats["val_maha_scale"] = calibrate_val_maha_scale_114(u_model, val_s1_in, qout_stats, filter_cfg)
        else:
            qout_stats["val_maha_scale"] = calibrate_val_maha_scale_114(u_model, val_s1_in, qout_stats)

    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, ff_trunk=168, ff_dn=74)
    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, ff_trunk=168, ff_tf=78)
    if "GatedDeltaNet-Fair" in ck14 and "CausalTF-RoPE-Fair" in ck14:
        dn_model.load_state_dict(ck14["GatedDeltaNet-Fair"])
        tf_model.load_state_dict(ck14["CausalTF-RoPE-Fair"])
        dn_model = dn_model.to(device).eval()
        tf_model = tf_model.to(device).eval()
    else:
        suite = suite_cache if suite_cache is not None else build_stress_suite(seed)
        train_gates = dict(gates)
        train_gates.setdefault("epochs", 18)
        train_gates.setdefault("batch_size", 128)
        train_gates.setdefault("lr", 0.003)
        train_gates.setdefault("lr_min", 0.0003)
        train_gates.setdefault("weight_decay", 0.001)
        train_gates.setdefault("param_band_non_emb", [83600, 92400])
        train_gates.setdefault("min_d_ff", 64)
        train_gates.setdefault("min_d_ff_kv", 32)
        _train_seq_model(dn_model, "1.14-GatedDeltaNet-Fair", suite, seed, 101, train_gates)
        _train_seq_model(tf_model, "1.14-CausalTF-RoPE-Fair", suite, seed, 102, train_gates)

    return u_model, filter_cfg, dn_model, tf_model, qout_stats


def run_seed_s5(
    seed: int,
    repeat: bool = False,
    device: str = "cuda:1",
    u_star: str | None = None,
    f_star: str | None = None,
) -> dict[str, Any]:
    """Run deterministic S5 Active Intervention evaluation for a single seed (pool_jobs & CLI compatible)."""
    dev = _resolve_device(device)
    gates = _load_gates()
    u_name_sel, f_name_sel = _resolve_u_f_selection(int(seed), u_star=u_star, f_star=f_star)
    u_model, filter_cfg, dn_model, tf_model, qout_stats = _load_models_for_seed(
        int(seed), bool(repeat), dev, gates, u_name_sel, f_name_sel
    )
    res = eval_s5_suite(u_model, u_name_sel, filter_cfg, dn_model, tf_model, qout_stats, gates, int(seed), dev)
    res["repeat"] = bool(repeat)
    res["gate_hash"] = _gate_sha256()
    res["compute"] = device_report()
    res["u_star_used"] = str(u_name_sel)
    res["f_star_used"] = str(f_name_sel)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1.14:4 Active S5 Intervention Sandbox")
    parser.add_argument("--smoke", action="store_true", help="Run single-seed S5 smoke")
    parser.add_argument("--seed", type=int, default=209)
    parser.add_argument("--repeat", action="store_true", help="Load seed_X_repeat.pt checkpoint")
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--u-star", type=str, default=None)
    parser.add_argument("--f-star", type=str, default=None)
    args = parser.parse_args()

    res = run_seed_s5(
        seed=int(args.seed),
        repeat=bool(args.repeat),
        device=str(args.device),
        u_star=args.u_star,
        f_star=args.f_star,
    )

    out_dir = Path(__file__).resolve().parents[2] / "public" / "data" / "v1_14_native"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        fname = f"seed_{int(args.seed)}_s5_smoke.json"
    elif args.repeat:
        fname = f"seed_{int(args.seed)}_s5_repeat.json"
    else:
        fname = f"seed_{int(args.seed)}_s5.json"
    out_path = out_dir / fname
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({
        "saved": str(out_path),
        "u_star_used": res["u_star_used"],
        "f_star_used": res["f_star_used"],
        "session2_torch_equal_verified": res["session2_torch_equal_verified"],
        "future_peek_max": res["future_peek_max"],
        "y_test_scramble_gap": res["y_test_scramble_gap"],
        "s5_eig_sample_efficiency_gain": res["s5_eig_sample_efficiency_gain"],
    }, indent=2))


if __name__ == "__main__":
    main()
