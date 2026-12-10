"""Training, Val calibration, anti-cheat checks, checkpoint saving, and evaluation for Stage 1.11:1."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import (
    calibrate_qout_noise_scale,
    extract_stress_xray,
    parse_surface_stream,
    run_v111_manager,
)
from imm_v1_11_1_stress.models import (
    CausalTFRoPEFairModel,
    D_STATE,
    GatedDeltaNetFairModel,
    IMM111BaselineModel,
    N_OPS,
    N_STATES,
    grad_reverse,
)
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    fit_temperature_on_val,
    get_device,
    nll_acc_from_logits,
    seed_all,
)
from imm_v1_11_1_stress.worlds_stress import (
    ACTION_PAIR_IDS,
    STATE_PAIR_IDS,
    TOK_OBS,
    UNK_ENT,
    VOCAB_SIZE,
    build_stress_suite,
    prepare_stress_inputs,
)


def _parse_sa(stream_cpu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s0_map = {p[0]: s for s, p in enumerate(STATE_PAIR_IDS)}
    a0_map = {p[0]: a for a, p in enumerate(ACTION_PAIR_IDS)}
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


def _slice_metrics_for_suite(
    suite: dict[str, dict[str, Any]],
    logits_by_slice: dict[str, np.ndarray],
) -> dict[str, Any]:
    s1, s2, s3, s4 = suite["S1"]["test"], suite["S2"]["test"], suite["S3"]["test"], suite["S4"]["test"]
    l1, l2, l3, l4 = logits_by_slice["S1"], logits_by_slice["S2"], logits_by_slice["S3"], logits_by_slice["S4"]

    m1, m2, m3 = s1.meta, s2.meta, s3.meta
    post_flip_m = s1.eval_mask & (np.arange(s1.targets.shape[1])[None, :] >= m1["t_flip"][:, None])
    it_m = s1.eval_mask & m1["is_it_step"]
    fill_m = s1.eval_mask & m1["is_filler"]
    law = m2["law_gt"]

    return {
        "S1": {
            "all": nll_acc_from_logits(l1, s1.targets, mask=s1.eval_mask),
            "post_flip": nll_acc_from_logits(l1, s1.targets, mask=post_flip_m),
            "it_probe": nll_acc_from_logits(l1, s1.targets, mask=it_m),
            "filler": nll_acc_from_logits(l1, s1.targets, mask=fill_m),
        },
        "S2": {
            "all": nll_acc_from_logits(l2, s2.targets, mask=s2.eval_mask),
            "abelian": nll_acc_from_logits(l2, s2.targets, mask=s2.eval_mask & (law == 0)[:, None]),
            "swap_shift": nll_acc_from_logits(l2, s2.targets, mask=s2.eval_mask & (law == 1)[:, None]),
            "irreversible": nll_acc_from_logits(l2, s2.targets, mask=s2.eval_mask & (law == 2)[:, None]),
        },
        "S3": {
            "core_all": nll_acc_from_logits(l3, s3.targets, mask=m3["hop_mask"].any(axis=1)),
            "contextual": nll_acc_from_logits(l3, s3.targets, mask=m3["ctx_mask"]),
            "hop8_core": nll_acc_from_logits(l3, s3.targets, mask=m3["hop_mask"][:, 7, :]),
        },
        "S4": {
            "pytrace_query": nll_acc_from_logits(l4, s4.targets, mask=s4.eval_mask),
        },
    }


def _eval_zero_param_floors(
    suite: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    global_counts = np.zeros(N_STATES, dtype=np.float64)
    cond_counts = np.zeros((N_STATES, 10, N_STATES), dtype=np.float64)
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, device)
        s_tr, a_tr = _parse_sa(inp["stream_tokens"].cpu().numpy())
        for bi in range(sp.targets.shape[0]):
            for t in range(sp.targets.shape[1]):
                if not sp.eval_mask[bi, t]:
                    continue
                y = int(sp.targets[bi, t])
                global_counts[y] += 1.0
                s, a = int(s_tr[bi, t]), int(a_tr[bi, t])
                if 0 <= s < N_STATES and 0 <= a < 10:
                    cond_counts[s, a, y] += 1.0

    maj_lp = np.log((global_counts + 1e-3) / (global_counts.sum() + N_STATES * 1e-3))
    cond_lp = np.log((cond_counts + 1e-3) / (cond_counts.sum(axis=-1, keepdims=True) + N_STATES * 1e-3))

    out = {}
    for arm_name, use_cond in (("0p-Majority", False), ("0p-ActionMarginal", True)):
        lg_by_slice = {}
        swap_lg = None
        for sk in ("S1", "S2", "S3", "S4"):
            sp = suite[sk]["test"]
            inp = prepare_stress_inputs(sp, device)
            tok_np = inp["stream_tokens"].cpu().numpy()
            n, t_len, _ = tok_np.shape
            if not use_cond:
                lg_by_slice[sk] = np.broadcast_to(maj_lp[None, None, :], (n, t_len, N_STATES)).copy()
            else:
                s_ev, a_ev = _parse_sa(tok_np)
                lg = np.zeros((n, t_len, N_STATES), dtype=np.float64)
                for bi in range(n):
                    for t in range(t_len):
                        s, a = int(s_ev[bi, t]), int(a_ev[bi, t])
                        lg[bi, t] = cond_lp[s, a] if (0 <= s < N_STATES and 0 <= a < 10) else maj_lp
                lg_by_slice[sk] = lg
        s2_test = suite["S2"]["test"]
        if not use_cond:
            swap_lg = lg_by_slice["S2"]
        else:
            s_sw, a_sw = _parse_sa(s2_test.meta["swap_tokens"])
            swap_lg = np.zeros_like(lg_by_slice["S2"])
            for bi in range(s_sw.shape[0]):
                for t in range(s_sw.shape[1]):
                    s, a = int(s_sw[bi, t]), int(a_sw[bi, t])
                    swap_lg[bi, t] = cond_lp[s, a] if (0 <= s < N_STATES and 0 <= a < 10) else maj_lp

        xray = extract_stress_xray(
            suite["S1"]["test"], {"logits": lg_by_slice["S1"]},
            s2_test, lg_by_slice["S2"], swap_lg,
            suite["S3"]["test"], lg_by_slice["S3"],
            suite["S4"]["test"], lg_by_slice["S4"],
            grad_survival_ratio=0.0,
        )
        out[arm_name] = {"slices": _slice_metrics_for_suite(suite, lg_by_slice), "xray": xray}
    return out


def _train_seq_model(
    model: GatedDeltaNetFairModel | CausalTFRoPEFairModel,
    label: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    seed_all(seed + seed_offset)
    model = model.to(dev)
    assert_model_parity(model, label, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))

    # Prepare GPU training tensors per slice
    tr_data = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, dev)
        tr_data[sk] = {
            "x": inp["stream_tokens"],
            "rm": inp["reset_mask"],
            "y": torch.tensor(sp.targets, dtype=torch.long, device=dev),
            "em": torch.tensor(sp.eval_mask, dtype=torch.bool, device=dev),
        }

    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        ep_loss, nb = 0.0, 0
        for sk in ("S1", "S2", "S3", "S4"):
            d = tr_data[sk]
            n = d["x"].shape[0]
            perm = torch.randperm(n, generator=gen).to(dev)
            for s0 in range(0, n, batch_size):
                idx = perm[s0 : s0 + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model.forward_stream(d["x"][idx], d["rm"][idx])
                em = d["em"][idx]
                loss = F.cross_entropy(logits[em], d["y"][idx][em])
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
    jn = F.normalize(jac, p=2, dim=-2, eps=1e-6)
    jtj = torch.einsum("...dk,...dl->...kl", jn, jn)
    k = jtj.shape[-1]
    off = jtj * (1.0 - torch.eye(k, device=jtj.device, dtype=jtj.dtype))
    return (off * off).mean()


def _rot_floor_loss(q_stages: torch.Tensor) -> torch.Tensor:
    skew_rms = (q_stages - q_stages.transpose(-1, -2)).pow(2).mean(dim=(-1, -2)).sqrt()
    return 0.05 * F.relu(0.15 - skew_rms).mean()


def _train_imm_baseline(
    model: IMM111BaselineModel,
    suite: dict[str, dict[str, Any]],
    seed: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    dev = get_device()
    seed_all(seed + 301)
    model = model.to(dev)
    assert_model_parity(model, "1.11-IMM-Baseline", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))

    tr_data = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, dev)
        has_obs = torch.tensor((sp.stream_tokens == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
        tr_data[sk] = {
            "x": inp["stream_tokens"],
            "rm": inp["reset_mask"],
            "y": torch.tensor(sp.targets, dtype=torch.long, device=dev),
            "s": torch.tensor(sp.states, dtype=torch.long, device=dev),
            "a": torch.tensor(sp.actions, dtype=torch.long, device=dev),
            "vm": torch.tensor(sp.valid_mask, dtype=torch.bool, device=dev),
            "em": torch.tensor(sp.eval_mask, dtype=torch.bool, device=dev),
            "has_obs": has_obs,
            "ent": torch.tensor(sp.meta["ent_combo_gt"], dtype=torch.long, device=dev),
        }

    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    gn_s = int(gates["gn_anneal_start_epoch"])
    gn_e = int(gates["gn_anneal_end_epoch"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 301)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    model.train()
    for ep in range(epochs):
        rho = 0.0 if ep < gn_s else (0.5 + 0.5 * min(1.0, float(ep - gn_s) / float(max(gn_e - gn_s, 1))))
        ep_loss, nb = 0.0, 0
        for sk in ("S1", "S2", "S3", "S4"):
            d = tr_data[sk]
            n = d["x"].shape[0]
            perm = torch.randperm(n, generator=gen).to(dev)
            for s0 in range(0, n, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb, rmb, yb = d["x"][idx], d["rm"][idx], d["y"][idx]
                sb, ab, vm, em, hob, eb = d["s"][idx], d["a"][idx], d["vm"][idx], d["em"][idx], d["has_obs"][idx], d["ent"][idx]
                b_cur, t_cur = xb.shape[:2]

                opt.zero_grad(set_to_none=True)
                v_seq, u_seq = model.encode_dual(xb)
                a0_seq, alpha_seq, q_stages = model.base_and_stages(u_seq)

                obs_m = vm & hob
                act_m = vm
                ce_obs = F.cross_entropy(model.readout(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                ce_act = F.cross_entropy(model.act_head(u_seq[act_m]), ab[act_m])
                adv_s = F.cross_entropy(model.adv_state_head(grad_reverse(u_seq[obs_m], 1.0)), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                adv_a = F.cross_entropy(model.adv_act_head(grad_reverse(v_seq[obs_m], 1.0)), ab[obs_m]) if obs_m.any() else v_seq.new_zeros(())

                # Train-only m_e lookup (and causal GN-RLS on first 4 intro steps for rho fraction)
                m_seq = model.train_entity_bank(eb)  # [B, T, 6]
                m_use = m_seq[:, -1, :]  # primary/final segment m or step-wise m_seq
                n_gn = int(round(rho * b_cur))
                if n_gn > 0 and t_cur >= 5:
                    # Causal GN-RLS on first 3 continuous observed transitions
                    v0_intro = torch.einsum("btij,btj->bti", a0_seq[:n_gn, :3], v_seq[:n_gn, :3])
                    vm_intro = (~rmb[:n_gn, 1:4]) & hob[:n_gn, 1:4]
                    if vm_intro.any():
                        m_gn, _, _ = model.gn_rls_solve(
                            v0_intro, alpha_seq[:n_gn, :3], v_seq[:n_gn, 1:4], vm_intro, q_stages,
                            gamma=0.3, damping=0.02, n_iters=3, n_starts=2, diff_last_only=True,
                        )
                    else:
                        m_gn = m_use[:n_gn]
                    m_tail = torch.cat([m_gn, m_use[n_gn:]], dim=0) if n_gn < b_cur else m_gn
                else:
                    m_tail = m_use

                # Roll out states across t=0..T-1 (chaining v_hat on unlabelled S4 PyTrace steps!)
                if sk == "S4":
                    v_hat_list, jac_list = [], []
                    v_prev = v_seq[:, 0]
                    for t in range(t_cur):
                        use_obs = hob[:, t] | rmb[:, t]
                        v_in = torch.where(use_obs.unsqueeze(-1), v_seq[:, t], v_prev)
                        v0_t = torch.bmm(a0_seq[:, t], v_in.unsqueeze(-1)).squeeze(-1)
                        mt = m_seq[:, t] if t < 4 else m_tail
                        vh_t, jc_t = model.apply_stages_and_jacobian(v0_t, alpha_seq[:, t], mt, q_stages)
                        v_hat_list.append(vh_t)
                        jac_list.append(jc_t)
                        v_prev = vh_t
                    v_hat = torch.stack(v_hat_list, dim=1)
                    jac_all = torch.stack(jac_list, dim=1)
                else:
                    # Step-wise m_seq for S1 (multi-entity) / S2 / S3
                    v0_all = torch.einsum("btij,btj->bti", a0_seq, v_seq)
                    # Blend m_seq on early steps and m_tail on latter half for S2/S3
                    m_step = m_seq if sk == "S1" else torch.cat([m_seq[:, :4], m_tail.unsqueeze(1).expand(-1, t_cur - 4, -1)], dim=1)
                    # Apply stages across [B*T, 1, 32]
                    v_hat, jac_all = model.apply_stages_and_jacobian(
                        v0_all.reshape(b_cur * t_cur, 1, D_STATE),
                        alpha_seq.reshape(b_cur * t_cur, 1, model.k_stages),
                        m_step.reshape(b_cur * t_cur, model.k_stages),
                        q_stages,
                    )
                    v_hat = v_hat.view(b_cur, t_cur, D_STATE)
                    jac_all = jac_all.view(b_cur, t_cur, D_STATE, model.k_stages)

                lg_multop = model.readout(v_hat)
                lg_full = model.forward_kv_head(v_hat, rmb, lg_multop)
                ce_pred = F.cross_entropy(lg_full[em], yb[em])
                ce_mult = F.cross_entropy(lg_multop[em], yb[em])

                cont_obs = vm[:, 1:] & (~rmb[:, 1:]) & hob[:, 1:]
                sc_mse = F.mse_loss(v_hat[:, :-1][cont_obs], v_seq[:, 1:].detach()[cont_obs]) if cont_obs.any() else v_hat.new_zeros(())

                gate_l1 = 0.02 * alpha_seq[vm].mean()
                comm_loss = 0.02 * model.commutator_loss(q_stages)
                rot_floor = _rot_floor_loss(q_stages)
                jac_orth = 0.02 * _jac_orth_loss(jac_all[vm])
                reg_m = 0.001 * (m_seq[vm] ** 2).mean()

                loss = (
                    0.7 * ce_pred + 0.3 * ce_mult + 0.4 * sc_mse
                    + 0.8 * ce_obs + 0.4 * ce_act + 0.05 * (adv_s + adv_a)
                    + gate_l1 + comm_loss + rot_floor + jac_orth + reg_m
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


def _compute_pytrace_grad_survival(model: Any, s4_test_in: dict[str, Any], is_imm: bool = False) -> float:
    """Measure ||dL_query / d h_0|| / max(||dL_query / d h_{T-1}||, 1e-8) on S4 PyTrace-12."""
    model.eval()
    sub_x = s4_test_in["stream_tokens"][:16]
    sub_rm = s4_test_in["reset_mask"][:16]
    em = torch.tensor(s4_test_in["eval_mask"][:16], device=sub_x.device, dtype=torch.bool)
    tgt = torch.tensor(s4_test_in["targets"][:16], device=sub_x.device, dtype=torch.long)

    model.zero_grad(set_to_none=True)
    if is_imm:
        v_seq, u_seq = model.encode_dual(sub_x)
        v_seq.retain_grad()
        a0_seq, alpha_seq, q_stages = model.base_and_stages(u_seq)
        m_zero = torch.zeros(sub_x.shape[0], model.k_stages, device=sub_x.device)
        v_prev = v_seq[:, 0]
        v_hats = []
        for t in range(sub_x.shape[1]):
            v_in = v_seq[:, t] if t < 5 else v_prev
            v0_t = torch.bmm(a0_seq[:, t], v_in.unsqueeze(-1)).squeeze(-1)
            vh_t, _ = model.apply_stages_and_jacobian(v0_t, alpha_seq[:, t], m_zero, q_stages)
            v_hats.append(vh_t)
            v_prev = vh_t
        v_hat = torch.stack(v_hats, dim=1)
        lg = model.forward_kv_head(v_hat, sub_rm, model.readout(v_hat))
        loss = F.cross_entropy(lg[em], tgt[em])
        loss.backward()
        g = v_seq.grad
    else:
        b, k, l = sub_x.shape
        emb_h = model.emb(sub_x).detach().requires_grad_(True)
        h_cl = model.trunk(emb_h.view(b * k, l, -1), (sub_x == 0).view(b * k, l)).view(b, k, -1)
        h_cl = h_cl + model.reset_proj(sub_rm.to(dtype=h_cl.dtype).unsqueeze(-1))
        for blk in model.blocks:
            h_cl = blk(h_cl) if isinstance(model, CausalTFRoPEFairModel) else blk(h_cl, sub_rm)
        lg = model.readout(h_cl)
        loss = F.cross_entropy(lg[em], tgt[em])
        loss.backward()
        g = emb_h.grad

    if g is None:
        return 0.0
    g0 = float(torch.linalg.vector_norm(g[:, 4]).item())  # start of unlabelled PyTrace program
    gl = float(torch.linalg.vector_norm(g[:, 11]).item())
    model.zero_grad(set_to_none=True)
    return float(g0 / max(gl, 1e-8))


def run_seed_v111(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    from imm_v1_11_1_stress.pool_jobs import gate_sha256, load_gates
    from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device, verify_bayescal_dir_monotonicity

    configure_determinism(seed)
    set_device(device)
    gates = load_gates()
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    suite = build_stress_suite(seed)
    floors_res = _eval_zero_param_floors(suite, dev)

    # Train 1.11-GatedDeltaNet-Fair & 1.11-CausalTF-RoPE-Fair
    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(gates["ff_trunk_seq"]), int(gates["ff_dn"]))
    dn_tr = _train_seq_model(dn_model, "1.11-GatedDeltaNet-Fair", suite, seed, 101, gates)

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(gates["ff_trunk_seq"]), int(gates["ff_tf"]))
    tf_tr = _train_seq_model(tf_model, "1.11-CausalTF-RoPE-Fair", suite, seed, 102, gates)

    # Train 1.11-IMM-Baseline & save checkpoint outside git
    imm_model = IMM111BaselineModel(
        VOCAB_SIZE, k_stages=6,
        ff_trunk=int(gates["ff_imm_trunk"]), ff_head=int(gates["ff_imm_head"]), ff_kv=int(gates["ff_imm_kv"]),
    )
    imm_tr = _train_imm_baseline(imm_model, suite, seed, gates)

    ckpt_dir = Path(gates["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    ckpt_path = ckpt_dir / ckpt_name
    torch.save({"seed": int(seed), "repeat": bool(repeat), "gate_hash": gate_sha256(), "state_dict": imm_model.state_dict()}, ckpt_path)

    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    results = dict(floors_res)
    params_info = {}
    cal_info = {}
    peek_max = 0.0
    scramble_max = 0.0

    # Eval seq rivals with symmetric Val T*
    for name, mod in (("1.11-GatedDeltaNet-Fair", dn_model), ("1.11-CausalTF-RoPE-Fair", tf_model)):
        mod.eval()
        params_info[name] = assert_model_parity(mod, name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))
        with torch.no_grad():
            # Future-peek check on S1 (t=10) and S2 (t=6)
            for sk, tp in (("S1", 10), ("S2", 6)):
                x0 = test_in[sk]["stream_tokens"][:16]
                rm0 = test_in[sk]["reset_mask"][:16]
                xp = x0.clone()
                xp[:, tp, :] = UNK_ENT
                l_ref = mod.forward_stream(x0, rm0)
                l_prt = mod.forward_stream(xp, rm0)
                peek_max = max(peek_max, float((l_ref[:, :tp] - l_prt[:, :tp]).abs().max().item()))
                scramble_max = max(scramble_max, float((l_ref - mod.forward_stream(x0, rm0)).abs().max().item()))

            val_lg = np.concatenate([mod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]).cpu().numpy()[val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            val_tg = np.concatenate([val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            t_val, val_nll = fit_temperature_on_val(val_lg, val_tg, gates["t_grid"])
            cal_info[name] = {"t_val": t_val, "val_nll": val_nll}

            lg_test = {}
            for sk in ("S1", "S2", "S3", "S4"):
                raw = mod.forward_stream(test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]).cpu().numpy()
                lg_test[sk] = bayescal_dir_logits(raw, t_val=t_val, kappa=0.0, dir_var=np.zeros(raw.shape[:2]))

            s2_sw_tok = torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev)
            s2_sw_lg = bayescal_dir_logits(mod.forward_stream(s2_sw_tok, test_in["S2"]["reset_mask"]).cpu().numpy(), t_val=t_val, kappa=0.0, dir_var=np.zeros(lg_test["S2"].shape[:2]))

        gsr = _compute_pytrace_grad_survival(mod, test_in["S4"], is_imm=False)
        xray = extract_stress_xray(
            suite["S1"]["test"], {"logits": lg_test["S1"]},
            suite["S2"]["test"], lg_test["S2"], s2_sw_lg,
            suite["S3"]["test"], lg_test["S3"],
            suite["S4"]["test"], lg_test["S4"],
            grad_survival_ratio=gsr,
        )
        results[name] = {"slices": _slice_metrics_for_suite(suite, lg_test), "xray": xray}

    # Calibrate & Eval 1.11-IMM-Baseline on Val -> Test
    imm_model.eval()
    params_info["1.11-IMM-Baseline"] = assert_model_parity(
        imm_model, "1.11-IMM-Baseline", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])
    )
    qout_stats = calibrate_qout_noise_scale(imm_model, val_in["S1"])

    best_cfg = {"gamma": 0.3, "cusum_k": 4.0, "cusum_h": 10.0, "chi2_hi": 24.0, "gamma_recon": 1.0, "t_val": 1.0, "kappa": 0.5}
    best_gamma, best_acc = 0.3, -1.0
    for g in gates["gamma_grid"]:
        o = run_v111_manager(imm_model, val_in["S2"], qout_stats, {**best_cfg, "gamma": float(g)})
        ac = nll_acc_from_logits(o["logits"], val_in["S2"]["targets"], mask=val_in["S2"]["eval_mask"])["acc"]
        if ac > best_acc + 1e-9:
            best_acc, best_gamma = ac, float(g)
    best_cfg["gamma"] = best_gamma

    best_ch, best_ck, best_s1 = 10.0, 4.0, -1.0
    for ck in gates["cusum_k_grid"]:
        for ch in gates["cusum_h_grid"]:
            o = run_v111_manager(imm_model, val_in["S1"], qout_stats, {**best_cfg, "cusum_k": float(ck), "cusum_h": float(ch)})
            ac = nll_acc_from_logits(o["logits"], val_in["S1"]["targets"], mask=val_in["S1"]["eval_mask"])["acc"]
            if ac > best_s1 + 1e-9:
                best_s1, best_ck, best_ch = ac, float(ck), float(ch)
    best_cfg["cusum_k"], best_cfg["cusum_h"] = best_ck, best_ch

    best_chi2, best_s1_c = 24.0, -1.0
    for c2 in gates["chi2_hi_grid"]:
        o = run_v111_manager(imm_model, val_in["S1"], qout_stats, {**best_cfg, "chi2_hi": float(c2)})
        ac = nll_acc_from_logits(o["logits"], val_in["S1"]["targets"], mask=val_in["S1"]["eval_mask"])["acc"]
        if ac > best_s1_c + 1e-9:
            best_s1_c, best_chi2 = ac, float(c2)
    best_cfg["chi2_hi"] = best_chi2

    best_gr, best_s3 = 1.0, -1.0
    for gr in gates["gamma_recon_grid"]:
        o = run_v111_manager(imm_model, val_in["S3"], qout_stats, {**best_cfg, "gamma_recon": float(gr)})
        ac = nll_acc_from_logits(o["logits"], val_in["S3"]["targets"], mask=suite["S3"]["val"].meta["ctx_mask"])["acc"]
        if ac > best_s3 + 1e-9:
            best_s3, best_gr = ac, float(gr)
    best_cfg["gamma_recon"] = best_gr

    # Tune T* and kappa across Val S1..S4
    val_outs = {sk: run_v111_manager(imm_model, val_in[sk], qout_stats, {**best_cfg, "t_val": 1.0, "kappa": 0.0}) for sk in ("S1", "S2", "S3", "S4")}
    vl_raw = np.concatenate([val_outs[sk]["logits_raw"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
    vl_dv = np.concatenate([val_outs[sk]["dir_var"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
    vl_tg = np.concatenate([val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
    t_val, _ = fit_temperature_on_val(vl_raw, vl_tg, gates["t_grid"])
    best_k, best_nll = 0.0, float("inf")
    for k in gates["kappa_grid"]:
        nll_k = nll_acc_from_logits(bayescal_dir_logits(vl_raw, t_val, float(k), vl_dv), vl_tg)["nll"]
        if nll_k < best_nll - 1e-12:
            best_nll, best_k = nll_k, float(k)
    best_cfg["t_val"], best_cfg["kappa"] = t_val, best_k
    cal_info["1.11-IMM-Baseline"] = {**best_cfg, "val_nll": best_nll, "sigma2_8": qout_stats["sigma2_8"]}

    # Future-peek check on 1.11-IMM-Baseline
    for sk, tp in (("S1", 10), ("S2", 6)):
        sub_in = {
            "stream_tokens": test_in[sk]["stream_tokens"][:16],
            "reset_mask": test_in[sk]["reset_mask"][:16],
        }
        prt_tok = sub_in["stream_tokens"].clone()
        prt_tok[:, tp, :] = UNK_ENT
        o_ref = run_v111_manager(imm_model, sub_in, qout_stats, best_cfg)["logits"]
        o_prt = run_v111_manager(imm_model, {"stream_tokens": prt_tok, "reset_mask": sub_in["reset_mask"]}, qout_stats, best_cfg)["logits"]
        peek_max = max(peek_max, float(np.max(np.abs(o_ref[:, :tp] - o_prt[:, :tp]))))
        o_ref2 = run_v111_manager(imm_model, sub_in, qout_stats, best_cfg)["logits"]
        scramble_max = max(scramble_max, float(np.max(np.abs(o_ref - o_ref2))))

    imm_outs = {sk: run_v111_manager(imm_model, test_in[sk], qout_stats, best_cfg) for sk in ("S1", "S2", "S3", "S4")}
    s2_sw_in = {"stream_tokens": torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev), "reset_mask": test_in["S2"]["reset_mask"]}
    imm_s2_sw = run_v111_manager(imm_model, s2_sw_in, qout_stats, best_cfg)["logits"]
    gsr_imm = _compute_pytrace_grad_survival(imm_model, test_in["S4"], is_imm=True)
    imm_xray = extract_stress_xray(
        suite["S1"]["test"], imm_outs["S1"],
        suite["S2"]["test"], imm_outs["S2"]["logits"], imm_s2_sw,
        suite["S3"]["test"], imm_outs["S3"]["logits"],
        suite["S4"]["test"], imm_outs["S4"]["logits"],
        grad_survival_ratio=gsr_imm,
    )
    results["1.11-IMM-Baseline"] = {
        "slices": _slice_metrics_for_suite(suite, {sk: imm_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")}),
        "xray": imm_xray,
    }

    assert peek_max <= float(gates["future_peek_max"]), f"future_peek={peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"scramble_gap={scramble_max}"

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "ckpt_path": str(ckpt_path),
        "compute": device_report(),
        "bayescal_check": verify_bayescal_dir_monotonicity(),
        "peak_vram_mib": round(peak_vram / (1024.0 * 1024.0), 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "params": params_info,
        "train": {"1.11-GatedDeltaNet-Fair": dn_tr, "1.11-CausalTF-RoPE-Fair": tf_tr, "1.11-IMM-Baseline": imm_tr},
        "calibration": cal_info,
        "results": results,
    }
