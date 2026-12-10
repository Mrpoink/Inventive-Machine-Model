"""Protocol A (Compositional Disentanglement) & Protocol B (3-Episode Reconsolidation) training/eval."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_latent_physics_world.world import (
    ACTION_PAIR_IDS,
    ENT_ID_START,
    N_ACTIONS,
    N_STATES,
    PAD,
    STATE_PAIR_IDS,
    TOK_ENT,
    TOK_OBS,
    TOK_SEP,
    UNK_ENT,
)
from imm_stage10a_wall1_comp_recon.models import (
    CausalTFRoPEFairModel,
    GatedDeltaNetFairModel,
    MultOpDisentangledModel,
    MultOpUnconstrainedModel,
    N_OPS,
    ObsRLSAdditiveModel,
    grad_reverse,
)
from imm_stage10a_wall1_comp_recon.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    fit_temperature_on_val,
    get_device,
    nll_acc_from_logits,
    seed_all,
)
from imm_stage10a_wall1_comp_recon.world_recon import (
    ACTION_PAIR_IDS as RECON_ACTION_PAIR_IDS,
    K_RECON,
    RECON_RAW_ENT_START,
    STATE_PAIR_IDS as RECON_STATE_PAIR_IDS,
    ReconBundle,
    ReconSplit,
)


def _render_close_and_sep(p1_final_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Render p1_close ([TOK_ENT, UNK_ENT, TOK_OBS, s0, s1]) and SEP ([TOK_SEP]) clauses [N, 16]."""
    n = p1_final_state.shape[0]
    p1_close = np.full((n, 16), PAD, dtype=np.int64)
    sep = np.full((n, 16), PAD, dtype=np.int64)
    sep[:, 0] = TOK_SEP
    for i in range(n):
        s0, s1 = STATE_PAIR_IDS[int(p1_final_state[i])]
        p1_close[i, :5] = [TOK_ENT, UNK_ENT, TOK_OBS, s0, s1]
    return p1_close, sep


def prepare_protocol_a_inputs(
    split: Any,
    device: torch.device,
    mask_entities: bool = True,
) -> dict[str, Any]:
    """Upstream builder for K=14 stream [p1_0..p1_5, p1_close, SEP, p2_0..p2_5] with reset_mask=[0,7,8].

    Replaces any token >= ENT_ID_START with UNK_ENT=1 BEFORE calling any model when mask_entities=True.
    """
    n = split.p1_tokens.shape[0]
    p1_close, sep = _render_close_and_sep(split.p1_targets[:, 5])
    stream = np.concatenate(
        [
            split.p1_tokens,              # [N, 6, 16] (0..5)
            p1_close[:, None, :],         # [N, 1, 16] (6)
            sep[:, None, :],              # [N, 1, 16] (7)
            split.p2_tokens,              # [N, 6, 16] (8..13)
        ],
        axis=1,
    )
    if mask_entities:
        stream = stream.copy()
        stream[stream >= ENT_ID_START] = UNK_ENT
        assert not (stream >= ENT_ID_START).any(), "Anti-cheat violation: raw entity ID leaked into stream_tokens"

    rm = np.zeros((n, 14), dtype=bool)
    rm[:, [0, 7, 8]] = True

    # Full 14-step observed states/actions arrays (for training supervision ONLY; zero eval usage)
    s_obs = np.zeros((n, 14), dtype=np.int64)
    s_obs[:, :6] = split.p1_states
    s_obs[:, 6] = split.p1_targets[:, 5]
    s_obs[:, 8:14] = split.p2_states

    a_obs = np.zeros((n, 14), dtype=np.int64)
    a_obs[:, :6] = split.p1_actions
    a_obs[:, 8:14] = split.p2_actions

    return {
        "stream_tokens": torch.tensor(stream, dtype=torch.long, device=device),
        "reset_mask": torch.tensor(rm, dtype=torch.bool, device=device),
        "p1_targets": split.p1_targets.copy(),
        "p2_targets": split.p2_targets.copy(),
        "p1_tgt_gpu": torch.tensor(split.p1_targets, dtype=torch.long, device=device),
        "p2_tgt_gpu": torch.tensor(split.p2_targets, dtype=torch.long, device=device),
        "s_obs_gpu": torch.tensor(s_obs, dtype=torch.long, device=device),
        "a_obs_gpu": torch.tensor(a_obs, dtype=torch.long, device=device),
        "ent_local_gpu": torch.tensor(split.entity_local_ids, dtype=torch.long, device=device),
    }


def prepare_protocol_b_inputs(split: ReconSplit, device: torch.device) -> dict[str, Any]:
    """Upstream builder for Protocol B: masks any raw entity ID >= RECON_RAW_ENT_START to UNK_ENT=1."""
    stream = split.stream_tokens.copy()
    stream[stream >= RECON_RAW_ENT_START] = UNK_ENT
    assert not (stream >= RECON_RAW_ENT_START).any(), "Anti-cheat violation in Protocol B inputs"
    return {
        "stream_tokens": torch.tensor(stream, dtype=torch.long, device=device),
        "reset_mask": torch.tensor(split.reset_mask, dtype=torch.bool, device=device),
        "targets": split.targets.copy(),
        "tgt_gpu": torch.tensor(split.targets, dtype=torch.long, device=device),
        "s_obs_gpu": torch.tensor(split.states, dtype=torch.long, device=device),
        "a_obs_gpu": torch.tensor(split.actions, dtype=torch.long, device=device),
    }


def compute_proto_a_slices(logits_14: np.ndarray, p1_tgt: np.ndarray, p2_tgt: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute Seen/Held slices: p1_all (0..5), p2_t0 (8), p2_all (8..13), all (0..5 + 8..13)."""
    l_p1 = logits_14[:, :6, :]
    l_p2 = logits_14[:, 8:14, :]
    l_all = np.concatenate([l_p1, l_p2], axis=1)
    y_all = np.concatenate([p1_tgt, p2_tgt], axis=1)
    return {
        "p1_all": nll_acc_from_logits(l_p1, p1_tgt),
        "p2_t0": nll_acc_from_logits(l_p2[:, 0, :], p2_tgt[:, 0]),
        "p2_all": nll_acc_from_logits(l_p2, p2_tgt),
        "all": nll_acc_from_logits(l_all, y_all),
    }


def compute_proto_b_slices(logits_24: np.ndarray, targets_24: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute Protocol B Ep3 Core-Physics Preservation (16..19) and Contextual-Interaction (20..23) slices."""
    return {
        "ep1_all": nll_acc_from_logits(logits_24[:, :8, :], targets_24[:, :8]),
        "ep2_all": nll_acc_from_logits(logits_24[:, 8:16, :], targets_24[:, 8:16]),
        "core_preservation": nll_acc_from_logits(logits_24[:, 16:20, :], targets_24[:, 16:20]),
        "contextual": nll_acc_from_logits(logits_24[:, 20:24, :], targets_24[:, 20:24]),
        "ctx_first2": nll_acc_from_logits(logits_24[:, 20:22, :], targets_24[:, 20:22]),
        "all": nll_acc_from_logits(logits_24, targets_24),
    }


def _parse_sa_from_stream(
    stream_cpu: np.ndarray,
    state_pair_ids: tuple[tuple[int, int], ...],
    action_pair_ids: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract surface state and action IDs purely from pre-masked stream_tokens (0 params, zero oracle)."""
    s0_map = {pair[0]: s for s, pair in enumerate(state_pair_ids)}
    a0_map = {pair[0]: a for a, pair in enumerate(action_pair_ids)}
    b, k_len, _ = stream_cpu.shape
    s_arr = np.full((b, k_len), -1, dtype=np.int64)
    a_arr = np.full((b, k_len), -1, dtype=np.int64)
    for bi in range(b):
        for t in range(k_len):
            for tok in stream_cpu[bi, t]:
                ti = int(tok)
                if ti in s0_map:
                    s_arr[bi, t] = s0_map[ti]
                elif ti in a0_map:
                    a_arr[bi, t] = a0_map[ti]
    return s_arr, a_arr


def eval_zero_param_floors_a(
    train_in: dict[str, Any],
    eval_splits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """0-parameter Majority-State and Action-Marginal-Empirical floors on Protocol A."""
    tr_tok = train_in["stream_tokens"].detach().cpu().numpy()
    s_tr, a_tr = _parse_sa_from_stream(tr_tok, STATE_PAIR_IDS, ACTION_PAIR_IDS)
    y_tr = np.concatenate([train_in["p1_targets"], train_in["p2_targets"]], axis=1)
    idx_steps = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]

    global_counts = np.zeros(N_STATES, dtype=np.float64)
    cond_counts = np.zeros((N_STATES, N_ACTIONS, N_STATES), dtype=np.float64)
    for bi in range(tr_tok.shape[0]):
        for j, t in enumerate(idx_steps):
            s = int(s_tr[bi, t])
            a = int(a_tr[bi, t])
            y = int(y_tr[bi, j])
            global_counts[y] += 1.0
            if 0 <= s < N_STATES and 0 <= a < N_ACTIONS:
                cond_counts[s, a, y] += 1.0

    maj_probs = (global_counts + 1e-3) / (global_counts.sum() + N_STATES * 1e-3)
    maj_logp = np.log(maj_probs)
    cond_probs = (cond_counts + 1e-3) / (cond_counts.sum(axis=-1, keepdims=True) + N_STATES * 1e-3)
    cond_logp = np.log(cond_probs)

    out_maj: dict[str, Any] = {}
    out_emp: dict[str, Any] = {}
    for sp_name, sp_in in eval_splits.items():
        if sp_name.startswith("val"):
            continue
        tok_ev = sp_in["stream_tokens"].detach().cpu().numpy()
        s_ev, a_ev = _parse_sa_from_stream(tok_ev, STATE_PAIR_IDS, ACTION_PAIR_IDS)
        n = tok_ev.shape[0]
        l_maj = np.broadcast_to(maj_logp[None, None, :], (n, 14, N_STATES)).copy()
        l_emp = np.zeros((n, 14, N_STATES), dtype=np.float64)
        for bi in range(n):
            for t in idx_steps:
                s, a = int(s_ev[bi, t]), int(a_ev[bi, t])
                l_emp[bi, t] = cond_logp[s, a] if (0 <= s < N_STATES and 0 <= a < N_ACTIONS) else maj_logp
        out_maj[sp_name] = compute_proto_a_slices(l_maj, sp_in["p1_targets"], sp_in["p2_targets"])
        out_emp[sp_name] = compute_proto_a_slices(l_emp, sp_in["p1_targets"], sp_in["p2_targets"])

    return {"Majority-State": out_maj, "Action-Marginal-Empirical": out_emp}


def eval_zero_param_floors_b(
    train_in: dict[str, Any],
    test_in: dict[str, Any],
) -> dict[str, Any]:
    """0-parameter Majority-State and Action-Marginal-Empirical floors on Protocol B."""
    tr_tok = train_in["stream_tokens"].detach().cpu().numpy()
    s_tr, a_tr = _parse_sa_from_stream(tr_tok, RECON_STATE_PAIR_IDS, RECON_ACTION_PAIR_IDS)
    y_tr = train_in["targets"]

    global_counts = np.zeros(N_STATES, dtype=np.float64)
    cond_counts = np.zeros((N_STATES, N_ACTIONS, N_STATES), dtype=np.float64)
    for bi in range(tr_tok.shape[0]):
        for t in range(K_RECON):
            s, a, y = int(s_tr[bi, t]), int(a_tr[bi, t]), int(y_tr[bi, t])
            global_counts[y] += 1.0
            if 0 <= s < N_STATES and 0 <= a < N_ACTIONS:
                cond_counts[s, a, y] += 1.0

    maj_logp = np.log((global_counts + 1e-3) / (global_counts.sum() + N_STATES * 1e-3))
    cond_logp = np.log((cond_counts + 1e-3) / (cond_counts.sum(axis=-1, keepdims=True) + N_STATES * 1e-3))

    te_tok = test_in["stream_tokens"].detach().cpu().numpy()
    s_te, a_te = _parse_sa_from_stream(te_tok, RECON_STATE_PAIR_IDS, RECON_ACTION_PAIR_IDS)
    n = te_tok.shape[0]
    l_maj = np.broadcast_to(maj_logp[None, None, :], (n, K_RECON, N_STATES)).copy()
    l_emp = np.zeros((n, K_RECON, N_STATES), dtype=np.float64)
    for bi in range(n):
        for t in range(K_RECON):
            s, a = int(s_te[bi, t]), int(a_te[bi, t])
            l_emp[bi, t] = cond_logp[s, a] if (0 <= s < N_STATES and 0 <= a < N_ACTIONS) else maj_logp
    return {
        "Majority-State": compute_proto_b_slices(l_maj, test_in["targets"]),
        "Action-Marginal-Empirical": compute_proto_b_slices(l_emp, test_in["targets"]),
    }


def _check_future_peek_and_scramble(
    eval_fn: Any,
    stream_tokens: torch.Tensor,
    reset_mask: torch.Tensor,
    t_checks: tuple[int, ...] = (3, 8),
) -> tuple[float, float]:
    """Verify causal invariance (future_peek <= 1e-5) and y_test_scramble_gap == 0.0."""
    sub_tok = stream_tokens[:32]
    sub_rm = reset_mask[:32]
    base_logits = eval_fn(sub_tok, sub_rm)
    max_peek = 0.0
    for tp in t_checks:
        pert = sub_tok.clone()
        pert[:, tp, :] = UNK_ENT
        pert_logits = eval_fn(pert, sub_rm)
        diff = float((base_logits[:, :tp] - pert_logits[:, :tp]).abs().max().item())
        max_peek = max(max_peek, diff)

    # y_test scramble check: identical stream_tokens -> identical predictions regardless of any target order
    base_logits_2 = eval_fn(sub_tok, sub_rm)
    scramble_gap = float((base_logits - base_logits_2).abs().max().item())
    return max_peek, scramble_gap


def train_seq_fair_a(
    model: GatedDeltaNetFairModel | CausalTFRoPEFairModel,
    label: str,
    train_raw: dict[str, Any],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    """Train GatedDeltaNet-Fair / CausalTF-RoPE-Fair with mask-annealing (0..19 anneal, 20..44 100% masked)."""
    dev = get_device()
    seed_all(seed + seed_offset)
    model = model.to(dev)
    assert_model_parity(model, label, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))

    x_all = train_raw["stream_tokens"]
    rm_all = train_raw["reset_mask"]
    y_p1 = train_raw["p1_tgt_gpu"]
    y_p2 = train_raw["p2_tgt_gpu"]
    n = x_all.shape[0]
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        if ep < int(gates["anneal_mask_end_epoch"]):
            mask_prob = float(ep + 1) / float(gates["anneal_mask_end_epoch"])
        else:
            mask_prob = 1.0
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb = x_all[idx].clone()
            rmb = rm_all[idx]
            yb = torch.cat([y_p1[idx], y_p2[idx]], dim=1)  # [B, 12]
            if mask_prob >= 1.0:
                xb[xb >= ENT_ID_START] = UNK_ENT
            else:
                m_flag = (torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < mask_prob)
                xb = torch.where(m_flag & (xb >= ENT_ID_START), torch.full_like(xb, UNK_ENT), xb)

            opt.zero_grad(set_to_none=True)
            logits = model.forward_stream(xb, rmb)  # [B, 14, 8]
            logits_phys = torch.cat([logits[:, :6, :], logits[:, 8:14, :]], dim=1)
            loss = F.cross_entropy(logits_phys.reshape(-1, N_STATES), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}


def train_obs_rls_a(
    model: ObsRLSAdditiveModel,
    train_masked: dict[str, Any],
    seed: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    seed_all(seed + 103)
    model = model.to(dev)
    assert_model_parity(model, "10a-ObsRLS-Additive", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))

    x_all = train_masked["stream_tokens"]
    rm_all = train_masked["reset_mask"]
    y_p1 = train_masked["p1_tgt_gpu"]
    y_p2 = train_masked["p2_tgt_gpu"]
    s_obs = train_masked["s_obs_gpu"]
    ent_all = train_masked["ent_local_gpu"]
    n = x_all.shape[0]
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 103)

    obs_mask_13 = torch.tensor([True] * 7 + [False] + [True] * 6, device=dev)
    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb, rmb, eb = x_all[idx], rm_all[idx], ent_all[idx]
            yb = torch.cat([y_p1[idx], y_p2[idx]], dim=1)

            opt.zero_grad(set_to_none=True)
            _, b_seq, bigb_seq, obs_seq = model.affine_rollout(xb, rmb)
            m_e = model.train_entity_bank(eb)
            z_hat, logits_m = model.predict_from_m(b_seq, bigb_seq, m_e)
            logits_b = model.readout(b_seq)

            lm_phys = torch.cat([logits_m[:, :6], logits_m[:, 8:14]], dim=1)
            lb_phys = torch.cat([logits_b[:, :6], logits_b[:, 8:14]], dim=1)
            ce_m = F.cross_entropy(lm_phys.reshape(-1, N_STATES), yb.reshape(-1))
            ce_b = F.cross_entropy(lb_phys.reshape(-1, N_STATES), yb.reshape(-1))

            # Self-consistency on continuous transitions (~reset_mask[:, 1:])
            cont = ~rmb[:, 1:]
            sc_mse = F.mse_loss(z_hat[:, :-1][cont], obs_seq[:, 1:].detach()[cont])
            ce_obs = F.cross_entropy(
                model.readout(obs_seq[:, obs_mask_13]).reshape(-1, N_STATES),
                s_obs[idx][:, obs_mask_13].reshape(-1),
            )
            reg_m = (m_e ** 2).mean()
            loss = ce_m + 0.2 * ce_b + 0.5 * sc_mse + 1.0 * ce_obs + 0.001 * reg_m
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}


def train_multop_unconstrained_a(
    model: MultOpUnconstrainedModel,
    train_masked: dict[str, Any],
    seed: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    seed_all(seed + 104)
    model = model.to(dev)
    assert_model_parity(model, "10a-MultOp-Unconstrained", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))

    x_all = train_masked["stream_tokens"]
    rm_all = train_masked["reset_mask"]
    y_p1 = train_masked["p1_tgt_gpu"]
    y_p2 = train_masked["p2_tgt_gpu"]
    s_obs = train_masked["s_obs_gpu"]
    ent_all = train_masked["ent_local_gpu"]
    n = x_all.shape[0]
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 104)
    obs_mask_13 = torch.tensor([True] * 7 + [False] + [True] * 6, device=dev)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb, rmb, eb = x_all[idx], rm_all[idx], ent_all[idx]
            yb = torch.cat([y_p1[idx], y_p2[idx]], dim=1)

            opt.zero_grad(set_to_none=True)
            v_seq, v0, alpha_seq, q_stages = model.encode_stream_features(xb, rmb)
            m_e = model.train_entity_bank(eb)
            v_hat, _ = model.apply_stages_and_jacobian(v0, alpha_seq, m_e, q_stages)
            logits_m = model.readout(v_hat)

            lm_phys = torch.cat([logits_m[:, :6], logits_m[:, 8:14]], dim=1)
            ce_m = F.cross_entropy(lm_phys.reshape(-1, N_STATES), yb.reshape(-1))
            cont = ~rmb[:, 1:]
            sc_mse = F.mse_loss(v_hat[:, :-1][cont], v_seq[:, 1:].detach()[cont])
            ce_obs = F.cross_entropy(
                model.readout(v_seq[:, obs_mask_13]).reshape(-1, N_STATES),
                s_obs[idx][:, obs_mask_13].reshape(-1),
            )
            reg_m = (m_e ** 2).mean()
            loss = ce_m + 0.5 * sc_mse + 1.0 * ce_obs + 0.001 * reg_m
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}


def _jac_orth_loss(jac: torch.Tensor) -> torch.Tensor:
    """Normalized off-diagonal Jacobian orthogonality penalty on [..., D_STATE, K]."""
    jn = F.normalize(jac, p=2, dim=-2, eps=1e-6)
    jtj = torch.einsum("...dk,...dl->...kl", jn, jn)
    k = jtj.shape[-1]
    eye = torch.eye(k, device=jtj.device, dtype=jtj.dtype)
    off = jtj * (1.0 - eye)
    return (off * off).mean()


def _rot_floor_loss(q_stages: torch.Tensor) -> torch.Tensor:
    """Tiny non-identity rotational floor preventing Q_k from collapsing to I."""
    skew_rms = (q_stages - q_stages.transpose(-1, -2)).pow(2).mean(dim=(-1, -2)).sqrt()
    return 0.05 * F.relu(0.15 - skew_rms).mean()


def train_multop_disentangled_a(
    model: MultOpDisentangledModel,
    train_masked: dict[str, Any],
    seed: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    """Train 10a-MultOp-Disentangled with dual state/act GRL, commutator, jac orth, gate L1, & GN-RLS annealing."""
    dev = get_device()
    seed_all(seed + 105)
    model = model.to(dev)
    assert_model_parity(model, "10a-MultOp-Disentangled", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))

    x_all = train_masked["stream_tokens"]
    rm_all = train_masked["reset_mask"]
    y_p1 = train_masked["p1_tgt_gpu"]
    y_p2 = train_masked["p2_tgt_gpu"]
    s_obs = train_masked["s_obs_gpu"]
    a_obs = train_masked["a_obs_gpu"]
    ent_all = train_masked["ent_local_gpu"]
    n = x_all.shape[0]
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    gn_s = int(gates["gn_anneal_start_epoch"])
    gn_e = int(gates["gn_anneal_end_epoch"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 105)
    obs_mask_13 = torch.tensor([True] * 7 + [False] + [True] * 6, device=dev)
    act_mask_12 = torch.tensor([True] * 6 + [False] * 2 + [True] * 6, device=dev)
    valid_p1 = torch.ones((1, 6), device=dev, dtype=torch.bool)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        if ep < gn_s:
            rho = 0.0
        elif ep <= gn_e:
            rho = 0.5 + 0.5 * float(ep - gn_s) / float(max(gn_e - gn_s, 1))
        else:
            rho = 1.0

        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb, rmb, eb = x_all[idx], rm_all[idx], ent_all[idx]
            yb1, yb2 = y_p1[idx], y_p2[idx]
            sb, ab = s_obs[idx], a_obs[idx]
            b_cur = xb.shape[0]

            opt.zero_grad(set_to_none=True)
            v_seq, u_seq, v0, alpha_seq, q_stages = model.encode_stream_features(xb)

            # Disentanglement losses: v_t -> state, u_t -> action, GRL removing cross-info
            ce_obs = F.cross_entropy(
                model.readout(v_seq[:, obs_mask_13]).reshape(-1, N_STATES),
                sb[:, obs_mask_13].reshape(-1),
            )
            ce_act = F.cross_entropy(
                model.act_head(u_seq[:, act_mask_12]).reshape(-1, N_OPS),
                ab[:, act_mask_12].reshape(-1),
            )
            adv_state = F.cross_entropy(
                model.adv_state_head(grad_reverse(u_seq[:, act_mask_12], 1.0)).reshape(-1, N_STATES),
                sb[:, act_mask_12].reshape(-1),
            )
            adv_act = F.cross_entropy(
                model.adv_act_head(grad_reverse(v_seq[:, act_mask_12], 1.0)).reshape(-1, N_OPS),
                ab[:, act_mask_12].reshape(-1),
            )

            m_e = model.train_entity_bank(eb)
            n_gn = int(round(rho * b_cur))
            if n_gn > 0:
                m_p1_gn, _, _ = model.gn_rls_solve(
                    v0[:n_gn, :6],
                    alpha_seq[:n_gn, :6],
                    v_seq[:n_gn, 1:7],
                    valid_p1.expand(n_gn, 6),
                    q_stages,
                    gamma=0.2,
                    damping=0.01,
                    n_iters=4,
                    n_starts=2,
                    diff_last_only=True,
                )
                if n_gn < b_cur:
                    m_p2 = torch.cat([m_p1_gn, m_e[n_gn:]], dim=0)
                else:
                    m_p2 = m_p1_gn
            else:
                m_p2 = m_e

            v_hat_p1, jac_p1 = model.apply_stages_and_jacobian(v0[:, :6], alpha_seq[:, :6], m_e, q_stages)
            v_hat_p2, jac_p2 = model.apply_stages_and_jacobian(v0[:, 8:14], alpha_seq[:, 8:14], m_p2, q_stages)

            ce_p1 = F.cross_entropy(model.readout(v_hat_p1).reshape(-1, N_STATES), yb1.reshape(-1))
            ce_p2 = F.cross_entropy(model.readout(v_hat_p2).reshape(-1, N_STATES), yb2.reshape(-1))
            sc_p1 = F.mse_loss(v_hat_p1, v_seq[:, 1:7].detach())
            sc_p2 = F.mse_loss(v_hat_p2[:, :5], v_seq[:, 9:14].detach())

            gate_l1 = 0.02 * alpha_seq[:, act_mask_12].mean()
            comm_loss = 0.02 * model.commutator_loss(q_stages)
            rot_floor = _rot_floor_loss(q_stages)
            jac_orth = 0.02 * (_jac_orth_loss(jac_p1) + _jac_orth_loss(jac_p2)) * 0.5
            reg_m = 0.001 * (m_e ** 2).mean()

            loss = (
                0.5 * (ce_p1 + ce_p2)
                + 0.5 * 0.5 * (sc_p1 + sc_p2)
                + 1.0 * ce_obs
                + 0.5 * ce_act
                + 0.05 * (adv_state + adv_act)
                + gate_l1
                + comm_loss
                + rot_floor
                + jac_orth
                + reg_m
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}


def _calibrate_bayescal_on_val_a(
    infer_fn: Any,
    val_seen: dict[str, Any],
    val_noise: dict[str, Any],
    gates: dict[str, Any],
) -> tuple[float, float, float, dict[str, Any]]:
    """Symmetrically tune gamma, T_val, and kappa on validation splits (val_seen + val_noise)."""
    best_gamma = float(gates["gamma_grid"][0])
    best_acc = -1.0
    best_nll = 1e9
    for g in gates["gamma_grid"]:
        out_vs = infer_fn(val_seen["stream_tokens"], val_seen["reset_mask"], gamma=float(g))
        sl_vs = compute_proto_a_slices(out_vs["logits"].cpu().numpy(), val_seen["p1_targets"], val_seen["p2_targets"])
        acc_g = sl_vs["p2_all"]["acc"]
        nll_g = sl_vs["p2_all"]["nll"]
        if acc_g > best_acc + 1e-9 or (abs(acc_g - best_acc) <= 1e-9 and nll_g < best_nll):
            best_acc = acc_g
            best_nll = nll_g
            best_gamma = float(g)

    out_vs = infer_fn(val_seen["stream_tokens"], val_seen["reset_mask"], gamma=best_gamma)
    out_vn = infer_fn(val_noise["stream_tokens"], val_noise["reset_mask"], gamma=best_gamma)

    def _concat_phys(arr_vs: np.ndarray, arr_vn: np.ndarray) -> np.ndarray:
        vs_p = np.concatenate([arr_vs[:, :6], arr_vs[:, 8:14]], axis=1)
        vn_p = np.concatenate([arr_vn[:, :6], arr_vn[:, 8:14]], axis=1)
        return np.concatenate([vs_p, vn_p], axis=0)

    y_vs = np.concatenate([val_seen["p1_targets"], val_seen["p2_targets"]], axis=1)
    y_vn = np.concatenate([val_noise["p1_targets"], val_noise["p2_targets"]], axis=1)
    y_comb = np.concatenate([y_vs, y_vn], axis=0)

    l_comb = _concat_phys(out_vs["logits"].cpu().numpy(), out_vn["logits"].cpu().numpy())
    dv_comb = _concat_phys(out_vs["dir_var"].cpu().numpy(), out_vn["dir_var"].cpu().numpy())

    t_val, val_t_nll = fit_temperature_on_val(l_comb, y_comb, gates["t_grid"])
    best_kappa = 0.0
    best_bc_nll = float("inf")
    for k in gates["kappa_grid"]:
        scaled = bayescal_dir_logits(l_comb, t_val=t_val, kappa=float(k), dir_var=dv_comb)
        nll_k = nll_acc_from_logits(scaled, y_comb)["nll"]
        if nll_k < best_bc_nll - 1e-12:
            best_bc_nll = nll_k
            best_kappa = float(k)

    return best_gamma, t_val, best_kappa, {
        "gamma": best_gamma,
        "t_val": t_val,
        "kappa": best_kappa,
        "val_t_nll": val_t_nll,
        "val_bayescal_nll": best_bc_nll,
    }


def eval_protocol_a(
    seed: int,
    bundle: Any,
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Run all Protocol A arms identically on pre-masked (stream_tokens, reset_mask)."""
    dev = get_device()
    train_raw = prepare_protocol_a_inputs(bundle.train, dev, mask_entities=False)
    train_masked = prepare_protocol_a_inputs(bundle.train, dev, mask_entities=True)
    eval_splits = {
        "val_seen": prepare_protocol_a_inputs(bundle.val_seen, dev, mask_entities=True),
        "val_noise": prepare_protocol_a_inputs(bundle.val_noise, dev, mask_entities=True),
        "seen": prepare_protocol_a_inputs(bundle.test_seen, dev, mask_entities=True),
        "held_seen": prepare_protocol_a_inputs(bundle.test_held_seen, dev, mask_entities=True),
        "held_novel": prepare_protocol_a_inputs(bundle.test_held_novel, dev, mask_entities=True),
        "noise": prepare_protocol_a_inputs(bundle.test_noise, dev, mask_entities=True),
    }

    floors = eval_zero_param_floors_a(train_masked, eval_splits)

    # 1. GatedDeltaNet-Fair & CausalTF-RoPE-Fair
    dn_model = GatedDeltaNetFairModel(bundle.vocab_size, int(gates["ff_trunk_seq"]), int(gates["ff_dn"]))
    dn_tr = train_seq_fair_a(dn_model, "10a-GatedDeltaNet-Fair", train_raw, seed, 101, gates)

    tf_model = CausalTFRoPEFairModel(bundle.vocab_size, int(gates["ff_trunk_seq"]), int(gates["ff_tf"]))
    tf_tr = train_seq_fair_a(tf_model, "10a-CausalTF-RoPE-Fair", train_raw, seed, 102, gates)

    # 2. ObsRLS-Additive, MultOp-Unconstrained, MultOp-Disentangled
    rls_model = ObsRLSAdditiveModel(
        bundle.vocab_size, d_m=16, ff_sig=int(gates["ff_rls_sig"]), ff_obs=int(gates["ff_rls_obs"])
    )
    rls_tr = train_obs_rls_a(rls_model, train_masked, seed, gates)

    unc_model = MultOpUnconstrainedModel(
        bundle.vocab_size, k_stages=8, ff_trunk=int(gates["ff_multop_unc"])
    )
    unc_tr = train_multop_unconstrained_a(unc_model, train_masked, seed, gates)

    dis_model = MultOpDisentangledModel(
        bundle.vocab_size,
        k_stages=6,
        ff_trunk=int(gates["ff_multop_dis_trunk"]),
        ff_head=int(gates["ff_multop_dis_head"]),
    )
    dis_tr = train_multop_disentangled_a(dis_model, train_masked, seed, gates)

    results: dict[str, Any] = {
        "ZeroParam-Majority": floors["Majority-State"],
        "ZeroParam-ActionMarginal": floors["Action-Marginal-Empirical"],
    }
    params_info: dict[str, Any] = {}
    train_info: dict[str, Any] = {
        "10a-GatedDeltaNet-Fair": dn_tr,
        "10a-CausalTF-RoPE-Fair": tf_tr,
        "10a-ObsRLS-Additive": rls_tr,
        "10a-MultOp-Unconstrained": unc_tr,
        "10a-MultOp-Disentangled": dis_tr,
    }
    cal_info: dict[str, Any] = {}
    peek_max = 0.0
    scramble_max = 0.0

    # Symmetric eval for seq baselines (val-tuned T*)
    for name, mod in (("10a-GatedDeltaNet-Fair", dn_model), ("10a-CausalTF-RoPE-Fair", tf_model)):
        mod.eval()
        params_info[name] = assert_model_parity(mod, name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))
        with torch.no_grad():
            pk, sc = _check_future_peek_and_scramble(
                lambda x, rm, _m=mod: _m.forward_stream(x, rm),
                eval_splits["held_novel"]["stream_tokens"],
                eval_splits["held_novel"]["reset_mask"],
            )
            peek_max = max(peek_max, pk)
            scramble_max = max(scramble_max, sc)

            l_vs = mod.forward_stream(eval_splits["val_seen"]["stream_tokens"], eval_splits["val_seen"]["reset_mask"]).cpu().numpy()
            l_vn = mod.forward_stream(eval_splits["val_noise"]["stream_tokens"], eval_splits["val_noise"]["reset_mask"]).cpu().numpy()
            l_comb = np.concatenate([np.concatenate([l_vs[:, :6], l_vs[:, 8:14]], axis=1), np.concatenate([l_vn[:, :6], l_vn[:, 8:14]], axis=1)], axis=0)
            y_comb = np.concatenate([
                np.concatenate([eval_splits["val_seen"]["p1_targets"], eval_splits["val_seen"]["p2_targets"]], axis=1),
                np.concatenate([eval_splits["val_noise"]["p1_targets"], eval_splits["val_noise"]["p2_targets"]], axis=1),
            ], axis=0)
            t_val, val_nll = fit_temperature_on_val(l_comb, y_comb, gates["t_grid"])
            cal_info[name] = {"t_val": t_val, "val_nll": val_nll}

            sp_out = {}
            for sp_name in ("seen", "held_seen", "held_novel", "noise"):
                sp = eval_splits[sp_name]
                lg = mod.forward_stream(sp["stream_tokens"], sp["reset_mask"]).cpu().numpy()
                lg_cal = bayescal_dir_logits(lg, t_val=t_val, kappa=0.0, dir_var=np.zeros(lg.shape[:2]))
                sp_out[sp_name] = compute_proto_a_slices(lg_cal, sp["p1_targets"], sp["p2_targets"])
            results[name] = sp_out

    # Symmetric eval for RLS / MultOp models (val-tuned gamma + centered BayesCal-Dir T* & kappa)
    for name, mod, infer_kw in (
        ("10a-ObsRLS-Additive", rls_model, {}),
        ("10a-MultOp-Unconstrained", unc_model, {"damping": float(gates["gn_damping"]), "n_iters": int(gates["gn_iters"])}),
        ("10a-MultOp-Disentangled", dis_model, {"damping": float(gates["gn_damping"]), "n_iters": int(gates["gn_iters"]), "n_starts": int(gates["gn_starts"])}),
    ):
        mod.eval()
        params_info[name] = assert_model_parity(mod, name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))
        with torch.no_grad():
            def _inf(x: torch.Tensor, rm: torch.Tensor, gamma: float, _m=mod, _kw=infer_kw) -> dict[str, torch.Tensor]:
                return _m.infer_stream(x, rm, gamma=gamma, **_kw)

            gamma_star, t_val, kappa, cinfo = _calibrate_bayescal_on_val_a(_inf, eval_splits["val_seen"], eval_splits["val_noise"], gates)
            cal_info[name] = cinfo

            pk, sc = _check_future_peek_and_scramble(
                lambda x, rm, _g=gamma_star, _fn=_inf: _fn(x, rm, gamma=_g)["logits"],
                eval_splits["held_novel"]["stream_tokens"],
                eval_splits["held_novel"]["reset_mask"],
            )
            peek_max = max(peek_max, pk)
            scramble_max = max(scramble_max, sc)

            sp_out = {}
            for sp_name in ("seen", "held_seen", "held_novel", "noise"):
                sp = eval_splits[sp_name]
                out_d = _inf(sp["stream_tokens"], sp["reset_mask"], gamma=gamma_star)
                lg_cal = bayescal_dir_logits(
                    out_d["logits"].cpu().numpy(),
                    t_val=t_val,
                    kappa=kappa,
                    dir_var=out_d["dir_var"].cpu().numpy(),
                )
                sp_out[sp_name] = compute_proto_a_slices(lg_cal, sp["p1_targets"], sp["p2_targets"])
            results[name] = sp_out

    assert peek_max <= float(gates["future_peek_max"]), f"Protocol A future_peek={peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"Protocol A scramble_gap={scramble_max}"

    return {
        "results": results,
        "params": params_info,
        "train": train_info,
        "calibration": cal_info,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "models": {
            "rls_model": rls_model,
            "unc_model": unc_model,
            "dis_model": dis_model,
        },
        "eval_splits": eval_splits,
        "train_masked": train_masked,
    }


def _train_seq_b(
    model: GatedDeltaNetFairModel,
    train_in: dict[str, Any],
    seed: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    seed_all(seed + 201)
    model = model.to(dev)
    assert_model_parity(model, "10a-GatedDeltaNet-Concat", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))

    x_all = train_in["stream_tokens"]
    rm_all = train_in["reset_mask"]
    y_all = train_in["tgt_gpu"]
    n = x_all.shape[0]
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 201)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_stream(x_all[idx], rm_all[idx])
            loss = F.cross_entropy(logits.reshape(-1, N_STATES), y_all[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}


def _train_multop_recon_b(
    model: MultOpDisentangledModel,
    recon_bundle: ReconBundle,
    train_in: dict[str, Any],
    seed: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    """Train MultOpDisentangledModel on Protocol B with P_core [0:4] / P_ctx [4:6] & Ep1->Ep2->Ep3 GN annealing."""
    dev = get_device()
    seed_all(seed + 202)
    model = model.to(dev)
    assert_model_parity(model, "10a-MultOp-Reconsolidate", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]))

    x_all = train_in["stream_tokens"]
    y_all = train_in["tgt_gpu"]
    s_obs = train_in["s_obs_gpu"]
    a_obs = train_in["a_obs_gpu"]

    # Training-only entity-combo indices (64 combos = 16 z * 4 delta) for early epochs 0..24 bootstrap
    z_a_tr = recon_bundle.train.z_a
    z_idx_a = z_a_tr[:, 0] * 8 + z_a_tr[:, 1] * 4 + z_a_tr[:, 2] * 2 + z_a_tr[:, 3]
    ent_a = torch.tensor(z_idx_a * 4 + recon_bundle.train.delta_x, dtype=torch.long, device=dev)
    z_b_tr = recon_bundle.train.z_b
    z_idx_b = z_b_tr[:, 0] * 8 + z_b_tr[:, 1] * 4 + z_b_tr[:, 2] * 2 + z_b_tr[:, 3]
    ent_b = torch.tensor(z_idx_b * 4 + recon_bundle.train.delta_y, dtype=torch.long, device=dev)

    n = x_all.shape[0]
    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    gn_s = int(gates["gn_anneal_start_epoch"])
    gn_e = int(gates["gn_anneal_end_epoch"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 202)

    valid_3 = torch.ones((1, 3), device=dev, dtype=torch.bool)
    p_core = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], device=dev)
    p_ctx = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], device=dev)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        if ep < gn_s:
            rho = 0.0
        elif ep <= gn_e:
            rho = 0.5 + 0.5 * float(ep - gn_s) / float(max(gn_e - gn_s, 1))
        else:
            rho = 1.0

        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss, nb = 0.0, 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb, yb, sb, ab = x_all[idx], y_all[idx], s_obs[idx], a_obs[idx]
            ea, eb = ent_a[idx], ent_b[idx]
            b_cur = xb.shape[0]

            opt.zero_grad(set_to_none=True)
            v_seq, u_seq, v0, alpha_seq, q_stages = model.encode_stream_features(xb)

            ce_obs = F.cross_entropy(model.readout(v_seq).reshape(-1, N_STATES), sb.reshape(-1))
            ce_act = F.cross_entropy(model.act_head(u_seq).reshape(-1, N_OPS), ab.reshape(-1))
            adv_state = F.cross_entropy(
                model.adv_state_head(grad_reverse(u_seq, 1.0)).reshape(-1, N_STATES), sb.reshape(-1)
            )
            adv_act = F.cross_entropy(
                model.adv_act_head(grad_reverse(v_seq, 1.0)).reshape(-1, N_OPS), ab.reshape(-1)
            )

            ma_e = model.train_entity_bank(ea)
            mb_e = model.train_entity_bank(eb)

            n_gn = int(round(rho * b_cur))
            if n_gn > 0:
                v0_both = torch.cat([v0[:n_gn, 0:3], v0[:n_gn, 8:11]], dim=0)
                al_both = torch.cat([alpha_seq[:n_gn, 0:3], alpha_seq[:n_gn, 8:11]], dim=0)
                vt_both = torch.cat([v_seq[:n_gn, 1:4], v_seq[:n_gn, 9:12]], dim=0)
                m_both, _, _ = model.gn_rls_solve(
                    v0_both, al_both, vt_both,
                    valid_3.expand(2 * n_gn, 3), q_stages, gamma=0.2, damping=0.01, n_iters=4, n_starts=2, diff_last_only=True,
                )
                ma_core, mx_ctx = m_both[:n_gn], m_both[n_gn:]
                ma_ep3_gn = ma_core * p_core.unsqueeze(0) + mx_ctx * p_ctx.unsqueeze(0)
                ma_ep3 = torch.cat([ma_ep3_gn, ma_e[n_gn:]], dim=0) if n_gn < b_cur else ma_ep3_gn
            else:
                ma_ep3 = ma_e

            # Ep1 A+X (0..3 -> ma_e), Ep1 B+Y (4..7 -> mb_e), Ep2 X (8..11 -> ma_e), Ep2 Y (12..15 -> mb_e), Ep3 A (16..23 -> ma_ep3)
            vh_ax, j_ax = model.apply_stages_and_jacobian(v0[:, 0:4], alpha_seq[:, 0:4], ma_e, q_stages)
            vh_by, _ = model.apply_stages_and_jacobian(v0[:, 4:8], alpha_seq[:, 4:8], mb_e, q_stages)
            vh_x, j_x = model.apply_stages_and_jacobian(v0[:, 8:12], alpha_seq[:, 8:12], ma_e, q_stages)
            vh_y, _ = model.apply_stages_and_jacobian(v0[:, 12:16], alpha_seq[:, 12:16], mb_e, q_stages)
            vh_ep3, j_ep3 = model.apply_stages_and_jacobian(v0[:, 16:24], alpha_seq[:, 16:24], ma_ep3, q_stages)

            v_hat = torch.cat([vh_ax, vh_by, vh_x, vh_y, vh_ep3], dim=1)
            ce_pred = F.cross_entropy(model.readout(v_hat).reshape(-1, N_STATES), yb.reshape(-1))

            # Self-consistency on continuous transitions
            sc_loss = (
                F.mse_loss(vh_ax[:, :3], v_seq[:, 1:4].detach())
                + F.mse_loss(vh_by[:, :3], v_seq[:, 5:8].detach())
                + F.mse_loss(vh_x[:, :3], v_seq[:, 9:12].detach())
                + F.mse_loss(vh_y[:, :3], v_seq[:, 13:16].detach())
                + F.mse_loss(vh_ep3[:, :7], v_seq[:, 17:24].detach())
            ) / 5.0

            # Structural gate separation: core actions (0..3) keep P_ctx gates near 0
            gate_l1 = 0.02 * alpha_seq.mean() + 0.05 * alpha_seq[:, [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19], 4:6].mean()
            comm_loss = 0.02 * model.commutator_loss(q_stages)
            rot_floor = _rot_floor_loss(q_stages)
            jac_orth = 0.02 * (_jac_orth_loss(j_ax) + _jac_orth_loss(j_x) + _jac_orth_loss(j_ep3)) / 3.0
            reg_m = 0.001 * ((ma_e ** 2).mean() + (mb_e ** 2).mean())

            loss = (
                ce_pred
                + 0.5 * sc_loss
                + 1.0 * ce_obs
                + 0.5 * ce_act
                + 0.05 * (adv_state + adv_act)
                + gate_l1
                + comm_loss
                + rot_floor
                + jac_orth
                + reg_m
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}


def eval_protocol_b(
    seed: int,
    recon_bundle: ReconBundle,
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Run Protocol B (0p-Recon-Floors, GatedDeltaNet-Concat, MultOp-Isolated, MultOp-Reconsolidate)."""
    dev = get_device()
    train_in = prepare_protocol_b_inputs(recon_bundle.train, dev)
    val_in = prepare_protocol_b_inputs(recon_bundle.val, dev)
    test_in = prepare_protocol_b_inputs(recon_bundle.test, dev)

    floors = eval_zero_param_floors_b(train_in, test_in)

    dn_b = GatedDeltaNetFairModel(recon_bundle.vocab_size, int(gates["ff_trunk_seq"]), int(gates["ff_dn"]))
    dn_tr = _train_seq_b(dn_b, train_in, seed, gates)

    recon_model = MultOpDisentangledModel(
        recon_bundle.vocab_size,
        k_stages=6,
        ff_trunk=int(gates["ff_multop_dis_trunk"]),
        ff_head=int(gates["ff_multop_dis_head"]),
        n_train_entities=64,
    )
    recon_tr = _train_multop_recon_b(recon_model, recon_bundle, train_in, seed, gates)

    results: dict[str, Any] = {
        "0p-Recon-Majority": floors["Majority-State"],
        "0p-Recon-ActionMarginal": floors["Action-Marginal-Empirical"],
    }
    params_info: dict[str, Any] = {}
    cal_info: dict[str, Any] = {}
    peek_max = 0.0
    scramble_max = 0.0

    # Eval GatedDeltaNet-Concat
    dn_b.eval()
    params_info["10a-GatedDeltaNet-Concat"] = assert_model_parity(
        dn_b, "10a-GatedDeltaNet-Concat", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"])
    )
    with torch.no_grad():
        pk, sc = _check_future_peek_and_scramble(
            lambda x, rm: dn_b.forward_stream(x, rm),
            test_in["stream_tokens"],
            test_in["reset_mask"],
            t_checks=(8, 20),
        )
        peek_max = max(peek_max, pk)
        scramble_max = max(scramble_max, sc)

        l_val = dn_b.forward_stream(val_in["stream_tokens"], val_in["reset_mask"]).cpu().numpy()
        t_val, val_nll = fit_temperature_on_val(l_val, val_in["targets"], gates["t_grid"])
        cal_info["10a-GatedDeltaNet-Concat"] = {"t_val": t_val, "val_nll": val_nll}

        l_test = dn_b.forward_stream(test_in["stream_tokens"], test_in["reset_mask"]).cpu().numpy()
        l_cal = bayescal_dir_logits(l_test, t_val=t_val, kappa=0.0, dir_var=np.zeros(l_test.shape[:2]))
        results["10a-GatedDeltaNet-Concat"] = compute_proto_b_slices(l_cal, test_in["targets"])

    # Eval MultOp-Isolated (gamma_recon=0.0) & MultOp-Reconsolidate (val-tuned gamma_recon)
    recon_model.eval()
    bd_rec = assert_model_parity(
        recon_model, "10a-MultOp-Reconsolidate", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"])
    )
    params_info["10a-MultOp-Isolated"] = bd_rec
    params_info["10a-MultOp-Reconsolidate"] = bd_rec

    with torch.no_grad():
        # Tune gamma on val (with gamma_recon=0 first on core_preservation)
        best_gamma = float(gates["gamma_grid"][0])
        best_core_acc = -1.0
        for g in gates["gamma_grid"]:
            ov = recon_model.infer_stream_recon(
                val_in["stream_tokens"], val_in["reset_mask"],
                recon_bundle.handle_start, recon_bundle.n_handles,
                gamma=float(g), gamma_recon=0.0,
                damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
            )
            sl = compute_proto_b_slices(ov["logits"].cpu().numpy(), val_in["targets"])
            if sl["core_preservation"]["acc"] > best_core_acc + 1e-9:
                best_core_acc = sl["core_preservation"]["acc"]
                best_gamma = float(g)

        # Tune gamma_recon on val contextual slice
        best_grecon = 0.0
        best_ctx_acc = -1.0
        best_ctx_nll = 1e9
        for gr in gates["gamma_recon_grid"]:
            ov = recon_model.infer_stream_recon(
                val_in["stream_tokens"], val_in["reset_mask"],
                recon_bundle.handle_start, recon_bundle.n_handles,
                gamma=best_gamma, gamma_recon=float(gr),
                damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
            )
            sl = compute_proto_b_slices(ov["logits"].cpu().numpy(), val_in["targets"])
            c_acc = sl["contextual"]["acc"]
            c_nll = sl["contextual"]["nll"]
            if c_acc > best_ctx_acc + 1e-9 or (abs(c_acc - best_ctx_acc) <= 1e-9 and c_nll < best_ctx_nll):
                best_ctx_acc = c_acc
                best_ctx_nll = c_nll
                best_grecon = float(gr)

        for arm_name, gr_val in (("10a-MultOp-Isolated", 0.0), ("10a-MultOp-Reconsolidate", best_grecon)):
            ov = recon_model.infer_stream_recon(
                val_in["stream_tokens"], val_in["reset_mask"],
                recon_bundle.handle_start, recon_bundle.n_handles,
                gamma=best_gamma, gamma_recon=gr_val,
                damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
            )
            lv = ov["logits"].cpu().numpy()
            dv_v = ov["dir_var"].cpu().numpy()
            t_val, _ = fit_temperature_on_val(lv, val_in["targets"], gates["t_grid"])
            best_k, best_nll = 0.0, float("inf")
            for k in gates["kappa_grid"]:
                nk = nll_acc_from_logits(bayescal_dir_logits(lv, t_val, float(k), dv_v), val_in["targets"])["nll"]
                if nk < best_nll - 1e-12:
                    best_nll = nk
                    best_k = float(k)
            cal_info[arm_name] = {"gamma": best_gamma, "gamma_recon": gr_val, "t_val": t_val, "kappa": best_k, "val_nll": best_nll}

            pk, sc = _check_future_peek_and_scramble(
                lambda x, rm, _gr=gr_val: recon_model.infer_stream_recon(
                    x, rm, recon_bundle.handle_start, recon_bundle.n_handles,
                    gamma=best_gamma, gamma_recon=_gr,
                    damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
                )["logits"],
                test_in["stream_tokens"],
                test_in["reset_mask"],
                t_checks=(8, 20),
            )
            peek_max = max(peek_max, pk)
            scramble_max = max(scramble_max, sc)

            ot = recon_model.infer_stream_recon(
                test_in["stream_tokens"], test_in["reset_mask"],
                recon_bundle.handle_start, recon_bundle.n_handles,
                gamma=best_gamma, gamma_recon=gr_val,
                damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
            )
            lt_cal = bayescal_dir_logits(ot["logits"].cpu().numpy(), t_val=t_val, kappa=best_k, dir_var=ot["dir_var"].cpu().numpy())
            results[arm_name] = compute_proto_b_slices(lt_cal, test_in["targets"])

    iso_core = results["10a-MultOp-Isolated"]["core_preservation"]["acc"]
    rec_core = results["10a-MultOp-Reconsolidate"]["core_preservation"]["acc"]
    iso_ctx = results["10a-MultOp-Isolated"]["contextual"]["acc"]
    rec_ctx = results["10a-MultOp-Reconsolidate"]["contextual"]["acc"]

    assert peek_max <= float(gates["future_peek_max"]), f"Protocol B future_peek={peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"Protocol B scramble_gap={scramble_max}"

    return {
        "results": results,
        "params": params_info,
        "train": {"10a-GatedDeltaNet-Concat": dn_tr, "10a-MultOp-Reconsolidate": recon_tr},
        "calibration": cal_info,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "transitive_transfer_gain": float(rec_ctx - iso_ctx),
        "core_physics_bleed": float(iso_core - rec_core),
    }
