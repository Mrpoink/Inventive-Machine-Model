"""Stage 1.14 Core Runner: 1.14:1 Causal Hazard Monitor, 1.14:2 Cabinet F0..F6, & 1.14:3 Trunks U0..U5."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import extract_stress_xray
from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel, _encode_clauses
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import (
    _compute_pytrace_grad_survival,
    _eval_zero_param_floors,
    _slice_metrics_for_suite,
    _train_seq_model,
)
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    get_device,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.managers_1_12 import verify_mackay_monotonicity
from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.filters_1_14_2 import (
    FILTERS_1_14_2,
    calibrate_val_maha_scale_114,
    filter_flags_1_14,
    precompute_trunk_cache_114,
    run_o1_streaming_114,
)
from imm_v1_14_native.hazard_1_14_1 import run_hazard_monitor_1_14_1
from imm_v1_14_native.trunks_1_14_3 import (
    U1ClusterMonoidModel,
    U2TicketContractionModel,
    U3FirstOrderHorizonModel,
    U4InverseDetailModel,
    U5UnifiedNativeModel,
    _BaseNativeTrunk114,
    train_trunk_1_14,
    verify_u_affine_scan_equivalence,
)

TRUNK_ORDER_1_14: tuple[str, ...] = ("U0", "U1", "U2", "U3", "U4", "U5")


def _compute_post_flip_recovery_steps(s1_split: Any, s1_logits: np.ndarray) -> float:
    m1 = s1_split.meta
    preds = np.argmax(s1_logits, axis=-1)
    n1, t_len = preds.shape
    recs = []
    for bi in range(n1):
        tfp = int(m1["t_flip"][bi])
        seg_len, rec_at = 0, None
        for t in range(max(0, tfp), t_len):
            if m1["ent_gt"][bi, t] != 0 or m1["is_it_step"][bi, t]:
                break
            if not s1_split.eval_mask[bi, t]:
                continue
            if rec_at is None and int(preds[bi, t]) == int(s1_split.targets[bi, t]):
                rec_at = seg_len
            seg_len += 1
        if seg_len > 0:
            recs.append(float(rec_at if rec_at is not None else seg_len))
    return float(np.mean(recs)) if recs else 0.0


def _rollout_s4_differentiable(
    model: Any,
    sub_x: torch.Tensor,
    sub_rm: torch.Tensor,
    m_val: torch.Tensor,
    from_emb: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable S4 rollout returning (logits, emb_h_or_v_seq, v_seq)."""
    if from_emb:
        b, k, l = sub_x.shape
        emb_h = model.emb(sub_x).detach().requires_grad_(True)
        pad_mask = sub_x == 0
        h_cl = model.trunk(emb_h.view(b * k, l, -1), pad_mask.view(b * k, l)).view(b, k, -1)
        hs = h_cl + model.state_ff2(F.gelu(model.state_ff1(model.state_ln(h_cl))))
        ha = h_cl + model.act_ff2(F.gelu(model.act_ff1(model.act_ln(h_cl))))
        v_seq = model.ln_state(model.w_state(hs))
        u_seq = model.ln_act(model.w_act(ha))
        anchor_t = emb_h
    else:
        v_seq, u_seq = model.encode_dual(sub_x)
        v_seq.retain_grad()
        anchor_t = v_seq

    sf = model.step_features(u_seq)
    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
    v_prev = v_seq[:, 0]
    has_ticket = isinstance(model, _BaseNativeTrunk114) and model.use_coord_erase
    q_tick = model.ticket_write(v_seq[:, 0]) if has_ticket else None
    v_hats = []
    for t in range(sub_x.shape[1]):
        v_in = v_seq[:, t] if t < 5 else v_prev
        if has_ticket and q_tick is not None:
            q_tick = torch.where((sub_rm[:, t] | (t == 0)).unsqueeze(-1), model.ticket_write(v_in), q_tick)
            if t >= 5:
                v_in = model.ticket_apply(v_in, u_seq[:, t], q_tick)
        v0_t = torch.bmm(sf["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
        if isinstance(model, AffineMonoidNapkinModel):
            vh_t, _ = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_val, sf["gens"], compute_jac=False
            )
        else:
            vh_t, _ = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_val, sf["gens"],
                c_cb=c_cb[:, t] if c_cb is not None else None,
                p_cb=p_cb[:, t] if p_cb is not None else None,
                compute_jac=False,
            )
        v_hats.append(vh_t)
        v_prev = vh_t
    v_hat = torch.stack(v_hats, dim=1)
    lg = model.forward_kv_head(v_hat, sub_rm, model.readout(v_hat))
    return lg, anchor_t, v_seq


def _compute_pytrace_grad_probes_114(model: Any, s4_test_in: dict[str, Any]) -> dict[str, float]:
    """Compute apple-to-apples emb_h grad ratio, state-chain grad ratio, and 2nd-order vs FO IEKF grad norm."""
    model.eval()
    sub_x = s4_test_in["stream_tokens"][:16]
    sub_rm = s4_test_in["reset_mask"][:16]
    em = torch.tensor(s4_test_in["eval_mask"][:16], device=sub_x.device, dtype=torch.bool)
    tgt = torch.tensor(s4_test_in["targets"][:16], device=sub_x.device, dtype=torch.long)
    m_zero = torch.zeros(sub_x.shape[0], model.k_stages, device=sub_x.device)

    # 1. Apple-to-apples emb_h grad ratio (matches GatedDeltaNet/CausalTF probe!)
    model.zero_grad(set_to_none=True)
    lg_e, emb_h, _ = _rollout_s4_differentiable(model, sub_x, sub_rm, m_zero, from_emb=True)
    F.cross_entropy(lg_e[em], tgt[em]).backward()
    ge = emb_h.grad
    if ge is not None:
        g4 = float(torch.linalg.vector_norm(ge[:, 4]).item())
        gl = float(torch.linalg.vector_norm(ge[:, 11]).item())
        emb_ratio = float(g4 / max(gl, 1e-8))
    else:
        emb_ratio = 0.0

    # 2. State-chain v_seq grad ratio
    model.zero_grad(set_to_none=True)
    lg_v, v_seq, _ = _rollout_s4_differentiable(model, sub_x, sub_rm, m_zero, from_emb=False)
    F.cross_entropy(lg_v[em], tgt[em]).backward()
    gv = v_seq.grad
    if gv is not None:
        v4 = float(torch.linalg.vector_norm(gv[:, 4]).item())
        vl = float(torch.linalg.vector_norm(gv[:, 11]).item())
        state_ratio = float(v4 / max(vl, 1e-8))
    else:
        state_ratio = 0.0

    # 3. IEKF 2nd-order vs 1st-order parameter grad norm on S4 4-step intro
    eye_k = torch.eye(model.k_stages, device=sub_x.device).unsqueeze(0)
    norms = {}
    for fo_mode in (False, True):
        model.zero_grad(set_to_none=True)
        v_s, u_s = model.encode_dual(sub_x)
        sf = model.step_features(u_s)
        mu = torch.zeros(sub_x.shape[0], model.k_stages, device=sub_x.device)
        lam = 0.3 * eye_k.expand(sub_x.shape[0], model.k_stages, model.k_stages).clone()
        for t in range(3):
            v0_t = torch.bmm(sf["a0"][:, t], v_s[:, t].unsqueeze(-1)).squeeze(-1)
            if isinstance(model, AffineMonoidNapkinModel):
                vp, jac = model.apply_monoid_and_jacobian(v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], mu, sf["gens"])
            else:
                vp, jac = model.apply_monoid_and_jacobian(
                    v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], mu, sf["gens"],
                    c_cb=sf["c_cb"][:, t] if "c_cb" in sf else None,
                    p_cb=sf["p_cb"][:, t] if "p_cb" in sf else None,
                )
            err = v_s[:, t + 1] - vp
            if fo_mode:
                with torch.no_grad():
                    lam_inv = torch.linalg.solve(lam.detach() + torch.einsum("bdk,bdl->bkl", jac.detach(), jac.detach()) + 0.02 * eye_k, eye_k).detach()
            else:
                lam_inv = torch.linalg.solve(lam + torch.einsum("bdk,bdl->bkl", jac, jac) + 0.02 * eye_k, eye_k)
            mu = mu + torch.bmm(lam_inv, torch.einsum("bdk,bd->bk", jac, err).unsqueeze(-1)).squeeze(-1)
        v0_q = torch.bmm(sf["a0"][:, 4], v_s[:, 4].unsqueeze(-1)).squeeze(-1)
        if isinstance(model, AffineMonoidNapkinModel):
            vh_q, _ = model.apply_monoid_and_jacobian(v0_q, sf["alpha"][:, 4], sf["erase_g"][:, 4], sf["p_anc"][:, 4], mu, sf["gens"], compute_jac=False)
        else:
            vh_q, _ = model.apply_monoid_and_jacobian(
                v0_q, sf["alpha"][:, 4], sf["erase_g"][:, 4], sf["p_anc"][:, 4], mu, sf["gens"],
                c_cb=sf["c_cb"][:, 4] if "c_cb" in sf else None,
                p_cb=sf["p_cb"][:, 4] if "p_cb" in sf else None,
                compute_jac=False,
            )
        loss_q = (vh_q ** 2).mean()
        loss_q.backward()
        tot_gn = sum(float(p.grad.pow(2).sum().item()) for p in model.parameters() if p.grad is not None) ** 0.5
        norms["fo" if fo_mode else "2nd"] = tot_gn
    model.zero_grad(set_to_none=True)

    return {
        "pytrace_grad_survival_ratio": emb_ratio,
        "pytrace_state_chain_grad_ratio": state_ratio,
        "iekf_2nd_order_grad_norm": norms["2nd"],
        "iekf_fo_grad_norm": norms["fo"],
    }


@torch.no_grad()
def _verify_o1_cabinet_bytes(model: Any, qout_stats: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify CabinetStateO1 exact byte footprint invariant across T=1, T=12, and T=48."""
    dev = get_device()
    sizes = {}
    for t_len in (1, 12, 48):
        inp = {"stream_tokens": torch.randint(10, 50, (2, t_len, 16), device=dev), "reset_mask": torch.zeros((2, t_len), dtype=torch.bool, device=dev)}
        out = run_o1_streaming_114(model, inp, qout_stats, cfg, track_state_bytes=True)
        sizes[f"T{t_len}"] = int(out["state_bytes_per_stream"])
    assert sizes["T1"] == sizes["T12"] == sizes["T48"], f"Non-O(1) cabinet growth: {sizes}"
    return {**sizes, "byte_diff": 0, "invariant": True}


@torch.no_grad()
def _verify_eval_isolation(model: Any, test_s1_in: dict[str, Any], qout_stats: dict[str, Any], cfg: dict[str, Any]) -> float:
    sub_in = {"stream_tokens": test_s1_in["stream_tokens"][:8], "reset_mask": test_s1_in["reset_mask"][:8]}
    orig_eb = model.train_entity_bank.weight.detach().clone()
    orig_inv = model.w_inv_detail.weight.detach().clone() if hasattr(model, "w_inv_detail") else None
    o1 = run_o1_streaming_114(model, sub_in, qout_stats, cfg)["logits"]
    model.train_entity_bank.weight.fill_(777.0)
    if orig_inv is not None:
        model.w_inv_detail.weight.fill_(777.0)
    o2 = run_o1_streaming_114(model, sub_in, qout_stats, cfg)["logits"]
    model.train_entity_bank.weight.copy_(orig_eb)
    if orig_inv is not None:
        model.w_inv_detail.weight.copy_(orig_inv)
    diff = float(np.max(np.abs(o1 - o2)))
    assert diff == 0.0, f"Training-only weights leaked into eval: diff={diff}"
    return diff


@torch.no_grad()
def _s2_irrev_cluster_entropy(model: Any, test_s2_in: dict[str, Any], s2_split: Any) -> float | None:
    if not (isinstance(model, _BaseNativeTrunk114) and model.use_cluster):
        return None
    ir_idx = np.where(s2_split.meta["law_gt"] == 2)[0]
    if len(ir_idx) == 0:
        return None
    x_ir = test_s2_in["stream_tokens"][torch.tensor(ir_idx, device=test_s2_in["stream_tokens"].device)]
    _, u_ir = model.encode_dual(x_ir)
    pi = model.step_features(u_ir)["pi_cluster"]  # [B_ir, T, 4]
    vm = torch.tensor(s2_split.valid_mask[ir_idx], device=x_ir.device, dtype=torch.bool)
    p_flat = pi[vm].clamp_min(1e-8)
    ent = -(p_flat * p_flat.log()).sum(dim=-1).mean()
    return float(ent.item())


def _eval_trunk_filter_114(
    model: Any,
    trunk_name: str,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, Any]],
    test_in: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    test_cache: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    grad_probes: dict[str, float],
    irrev_ent: float | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    dev = get_device()
    val_outs = {sk: run_o1_streaming_114(model, val_in[sk], qout_stats, cfg, cache=val_cache[sk]) for sk in ("S1", "S2", "S3", "S4")}
    test_outs = {sk: run_o1_streaming_114(model, test_in[sk], qout_stats, cfg, cache=test_cache[sk]) for sk in ("S1", "S2", "S3", "S4")}

    s2_sw_in = {
        "stream_tokens": torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev),
        "reset_mask": test_in["S2"]["reset_mask"],
    }
    s2_sw_out = run_o1_streaming_114(model, s2_sw_in, qout_stats, cfg)
    xray = extract_stress_xray(
        suite["S1"]["test"], test_outs["S1"],
        suite["S2"]["test"], test_outs["S2"]["logits"], s2_sw_out["logits"],
        suite["S3"]["test"], test_outs["S3"]["logits"],
        suite["S4"]["test"], test_outs["S4"]["logits"],
        grad_survival_ratio=grad_probes["pytrace_grad_survival_ratio"],
    )
    xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(suite["S1"]["test"], test_outs["S1"]["logits"])
    xray.update(grad_probes)

    # Wall collision rate across all evaluated steps S1..S4
    wc_list = [test_outs[sk]["wall_collisions"][suite[sk]["test"].eval_mask] for sk in ("S1", "S2", "S3", "S4")]
    xray["octant_wall_collision_rate"] = float(np.mean(np.concatenate(wc_list, axis=0)))
    xray["ticket_register_retention_norm"] = float(test_outs["S4"]["ticket_retention_norm"])
    if irrev_ent is not None:
        xray["s2_irrev_local_cluster_entropy"] = irrev_ent

    val_sl = _val_slices_from_outs(suite, val_outs)
    test_sl = _slice_metrics_for_suite(suite, {sk: test_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")})
    entry = {
        "trunk": trunk_name,
        "manager": cfg["cfg_name"],
        "val_composite": _composite_score(val_sl),
        "test_composite": _composite_score(test_sl),
        "val_slices": val_sl,
        "test_slices": test_sl,
        "xray": xray,
    }
    return entry, val_outs, test_outs


def _eval_seq_rivals_114(
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, Any]],
    test_in: dict[str, dict[str, Any]],
    seed: int,
    gates: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float, float]:
    dev = get_device()
    v111_gates = load_v111_gates()
    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"]))
    _train_seq_model(dn_model, "1.11-GatedDeltaNet-Fair", suite, seed, 101, {**v111_gates, "epochs": gates["epochs"]})
    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"]))
    _train_seq_model(tf_model, "1.11-CausalTF-RoPE-Fair", suite, seed, 102, {**v111_gates, "epochs": gates["epochs"]})

    res, params = {}, {}
    peek_max, scramble_max = 0.0, 0.0
    for name, mod in (("1.11-GatedDeltaNet-Fair", dn_model), ("1.11-CausalTF-RoPE-Fair", tf_model)):
        mod.eval()
        params[name] = assert_model_parity(mod, name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))
        with torch.no_grad():
            for sk, tp in (("S1", 10), ("S2", 6)):
                x0, rm0 = test_in[sk]["stream_tokens"][:16], test_in[sk]["reset_mask"][:16]
                xp = x0.clone()
                xp[:, tp, :] = 1
                l_ref = mod.forward_stream(x0, rm0)
                l_prt = mod.forward_stream(xp, rm0)
                peek_max = max(peek_max, float((l_ref[:, :tp] - l_prt[:, :tp]).abs().max().item()))
                scramble_max = max(scramble_max, float((l_ref - mod.forward_stream(x0, rm0)).abs().max().item()))

            val_lg = np.concatenate([mod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]).cpu().numpy()[val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            val_tg = np.concatenate([val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            t_val, _ = fit_temperature_on_val(val_lg, val_tg, v111_gates["t_grid"])

            lg_val, lg_test = {}, {}
            for sk in ("S1", "S2", "S3", "S4"):
                rv = mod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]).cpu().numpy()
                lg_val[sk] = {"logits": bayescal_dir_logits(rv, t_val=t_val, kappa=0.0, dir_var=np.zeros(rv.shape[:2]))}
                rt = mod.forward_stream(test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]).cpu().numpy()
                lg_test[sk] = bayescal_dir_logits(rt, t_val=t_val, kappa=0.0, dir_var=np.zeros(rt.shape[:2]))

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
        xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(suite["S1"]["test"], lg_test["S1"])
        val_sl = _val_slices_from_outs(suite, lg_val)
        test_sl = _slice_metrics_for_suite(suite, lg_test)
        res[name] = {
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
        }
    return res, {"GatedDeltaNet-Fair": dn_model, "CausalTF-RoPE-Fair": tf_model}, params, peek_max, scramble_max


def run_seed_1_14_core(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    """Execute 1.14:1, 1.14:2, & 1.14:3 for a single seed and save checkpoints outside git."""
    from imm_v1_14_native.pool_jobs import gate_sha256, load_gates

    configure_determinism(seed)
    set_device(device)
    gates = load_gates()
    v112_gates = load_v112_gates()
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    mackay_check = verify_mackay_monotonicity()

    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    # Verify upstream pre-masked input parity
    val_chk = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_chk = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}
    for sk in ("S1", "S2", "S3", "S4"):
        assert torch.equal(val_in[sk]["stream_tokens"], val_chk[sk]["stream_tokens"])
        assert torch.equal(test_in[sk]["stream_tokens"], test_chk[sk]["stream_tokens"])

    # Load locked T4 (U0) from v1_12_trunks_ckpts (ZERO retraining!)
    v112_ckpt_dir = Path(gates["v112_ckpt_dir"])
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    v112_ckpt_path = v112_ckpt_dir / ckpt_name
    if not v112_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked 1.12 T4 checkpoint: {v112_ckpt_path}")
    ck112 = torch.load(v112_ckpt_path, map_location=dev, weights_only=True)

    u0_model = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(v112_gates["ff_t4_trunk"])).to(dev)
    u0_model.load_state_dict(ck112["T4"])
    u0_model.eval()
    u0_params = assert_model_parity(u0_model, "U0-Locked-T4", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))

    w_out_u0 = u0_model.readout.weight.detach().to(dtype=torch.float32)
    q_o_u0, _ = torch.linalg.qr(w_out_u0.T)
    vc_u0 = {sk: precompute_trunk_cache_114(u0_model, val_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
    tc_u0 = {sk: precompute_trunk_cache_114(u0_model, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
    qo_u0 = {"p_out": q_o_u0.T, "sigma2_8": 0.25}
    qo_u0["val_maha_scale"] = calibrate_val_maha_scale_114(
        u0_model, val_in["S1"], qo_u0, filter_flags_1_14("F0", gates), cache=vc_u0["S1"]
    )
    val_maha_scales: dict[str, float] = {"U0": float(qo_u0["val_maha_scale"])}
    gp_u0 = _compute_pytrace_grad_probes_114(u0_model, test_in["S4"])

    # --- 1.14:2 Cabinet F0..F6 on locked T4 (U0) ---
    stage_1_14_2: dict[str, Any] = {}
    state_bytes_audit: dict[str, Any] = {}
    f0_val_outs = f0_test_outs = None
    for f_name in FILTERS_1_14_2:
        cfg = filter_flags_1_14(f_name, gates)
        state_bytes_audit[f"U0+{f_name}"] = _verify_o1_cabinet_bytes(u0_model, qo_u0, cfg)
        entry, v_outs, t_outs = _eval_trunk_filter_114(
            u0_model, "U0", suite, val_in, test_in, vc_u0, tc_u0, qo_u0, cfg, gp_u0
        )
        stage_1_14_2[f_name] = entry
        if f_name == "F0":
            f0_val_outs, f0_test_outs = v_outs, t_outs

    f0_post_flip = float(stage_1_14_2["F0"]["test_slices"]["S1"]["post_flip"]["acc"])
    f0_wall_coll = float(stage_1_14_2["F0"]["xray"]["octant_wall_collision_rate"])
    for f_name in FILTERS_1_14_2:
        stage_1_14_2[f_name]["xray"]["s1_post_flip_gain"] = float(
            stage_1_14_2[f_name]["test_slices"]["S1"]["post_flip"]["acc"] - f0_post_flip
        )
        stage_1_14_2[f_name]["xray"]["wall_collision_delta_vs_f0"] = float(
            stage_1_14_2[f_name]["xray"]["octant_wall_collision_rate"] - f0_wall_coll
        )

    f_best_val = max(("F1", "F2", "F3", "F4", "F5", "F6"), key=lambda fn: stage_1_14_2[fn]["val_composite"])

    # --- 1.14:1 Read-Only Hazard Monitor on Locked T4 + F0 ---
    stage_1_14_1 = run_hazard_monitor_1_14_1(
        u0_model, suite, val_in, test_in, vc_u0, tc_u0, qo_u0, gates,
        f0_val_outs=f0_val_outs, f0_test_outs=f0_test_outs,
    )

    # --- 1.14:3 Train U1..U5 + Fair Rivals & Save Checkpoint Outside Git ---
    u1_model = U1ClusterMonoidModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u1_trunk"]))
    u1_tr = train_trunk_1_14(u1_model, "U1-ClusterCodebook", suite, seed, 601, gates)
    torch.cuda.empty_cache()

    u2_model = U2TicketContractionModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u2_trunk"]))
    u2_tr = train_trunk_1_14(u2_model, "U2-TicketContraction", suite, seed, 602, gates)
    torch.cuda.empty_cache()

    u3_model = U3FirstOrderHorizonModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u3_trunk"]))
    u3_tr = train_trunk_1_14(u3_model, "U3-FirstOrderHorizon", suite, seed, 603, gates)
    torch.cuda.empty_cache()

    u4_model = U4InverseDetailModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u4_trunk"]))
    u4_tr = train_trunk_1_14(u4_model, "U4-InverseDetail", suite, seed, 604, gates)
    torch.cuda.empty_cache()

    u5_model = U5UnifiedNativeModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u5_trunk"]))
    u5_tr = train_trunk_1_14(u5_model, "U5-UnifiedNative", suite, seed, 605, gates)
    torch.cuda.empty_cache()

    zero_floors = _eval_zero_param_floors(suite, dev)
    rivals_seq, rival_models, rival_params, r_peek, r_scram = _eval_seq_rivals_114(suite, val_in, test_in, seed, gates)

    v114_ckpt_dir = Path(gates["v114_ckpt_dir"])
    v114_ckpt_dir.mkdir(parents=True, exist_ok=True)
    v114_ckpt_path = v114_ckpt_dir / ckpt_name
    torch.save(
        {
            "U1": u1_model.state_dict(),
            "U2": u2_model.state_dict(),
            "U3": u3_model.state_dict(),
            "U4": u4_model.state_dict(),
            "U5": u5_model.state_dict(),
            "GatedDeltaNet-Fair": rival_models["GatedDeltaNet-Fair"].state_dict(),
            "CausalTF-RoPE-Fair": rival_models["CausalTF-RoPE-Fair"].state_dict(),
        },
        v114_ckpt_path,
    )

    trunks = {"U0": u0_model, "U1": u1_model, "U2": u2_model, "U3": u3_model, "U4": u4_model, "U5": u5_model}
    params_info: dict[str, Any] = {"U0": u0_params, **rival_params}
    scan_diffs: dict[str, float] = {}
    eval_isolation_diffs: dict[str, float] = {}
    peek_max, scramble_max = r_peek, r_scram
    stage_1_14_3: dict[str, dict[str, Any]] = {}

    for t_name in TRUNK_ORDER_1_14:
        mod = trunks[t_name]
        mod.eval()
        if t_name != "U0":
            params_info[t_name] = assert_model_parity(
                mod, t_name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])
            )
        scan_diffs[t_name] = verify_u_affine_scan_equivalence(mod, dev)

        if t_name == "U0":
            qo, vc, tc, gp = qo_u0, vc_u0, tc_u0, gp_u0
        else:
            w_o = mod.readout.weight.detach().to(dtype=torch.float32)
            q_o, _ = torch.linalg.qr(w_o.T)
            vc = {sk: precompute_trunk_cache_114(mod, val_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
            tc = {sk: precompute_trunk_cache_114(mod, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
            qo = {"p_out": q_o.T, "sigma2_8": 0.25}
            qo["val_maha_scale"] = calibrate_val_maha_scale_114(
                mod, val_in["S1"], qo, filter_flags_1_14("F0", gates), cache=vc["S1"]
            )
            val_maha_scales[t_name] = float(qo["val_maha_scale"])
            gp = _compute_pytrace_grad_probes_114(mod, test_in["S4"])

        cfg_fb = filter_flags_1_14(f_best_val, gates)
        eval_isolation_diffs[t_name] = _verify_eval_isolation(mod, test_in["S1"], qo, cfg_fb)
        state_bytes_audit[f"{t_name}+{f_best_val}"] = _verify_o1_cabinet_bytes(mod, qo, cfg_fb)

        # Causal future-peek & scramble checks on S1 (t=10)
        sub_in = {"stream_tokens": test_in["S1"]["stream_tokens"][:16], "reset_mask": test_in["S1"]["reset_mask"][:16]}
        prt_tok = sub_in["stream_tokens"].clone()
        prt_tok[:, 10, :] = 1
        o_ref = run_o1_streaming_114(mod, sub_in, qo, cfg_fb)["logits"]
        o_prt = run_o1_streaming_114(mod, {"stream_tokens": prt_tok, "reset_mask": sub_in["reset_mask"]}, qo, cfg_fb)["logits"]
        peek_max = max(peek_max, float(np.max(np.abs(o_ref[:, :10] - o_prt[:, :10]))))
        o_ref2 = run_o1_streaming_114(mod, sub_in, qo, cfg_fb)["logits"]
        scramble_max = max(scramble_max, float(np.max(np.abs(o_ref - o_ref2))))

        ir_ent = _s2_irrev_cluster_entropy(mod, test_in["S2"], suite["S2"]["test"])
        stage_1_14_3[t_name] = {}
        if t_name == "U0":
            stage_1_14_3[t_name]["F0"] = dict(stage_1_14_2["F0"])
            stage_1_14_3[t_name]["F_best"] = dict(stage_1_14_2[f_best_val])
        else:
            for alias, fn in (("F0", "F0"), ("F_best", f_best_val)):
                cfg = filter_flags_1_14(fn, gates)
                entry, _, _ = _eval_trunk_filter_114(
                    mod, t_name, suite, val_in, test_in, vc, tc, qo, cfg, gp, irrev_ent=ir_ent
                )
                stage_1_14_3[t_name][alias] = entry

    assert peek_max <= float(gates["future_peek_max"]), f"future_peek violation: {peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"scramble violation: {scramble_max}"

    best_pair = max(
        ((t_n, f_a) for t_n in TRUNK_ORDER_1_14 for f_a in ("F0", "F_best")),
        key=lambda pm: stage_1_14_3[pm[0]][pm[1]]["val_composite"],
    )
    u0_f0_val = float(stage_1_14_3["U0"]["F0"]["val_composite"])
    u0_f0_test = float(stage_1_14_3["U0"]["F0"]["test_composite"])
    cand_val = float(stage_1_14_3[best_pair[0]][best_pair[1]]["val_composite"])
    cand_test = float(stage_1_14_3[best_pair[0]][best_pair[1]]["test_composite"])

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "v112_ckpt_path": str(v112_ckpt_path),
        "v114_ckpt_path": str(v114_ckpt_path),
        "compute": device_report(),
        "mackay_monotonicity_check": mackay_check,
        "eval_isolation_diffs": eval_isolation_diffs,
        "scan_equiv_diffs": scan_diffs,
        "val_maha_scales": val_maha_scales,
        "peak_vram_mib": round(peak_vram / (1024.0 * 1024.0), 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "params": params_info,
        "train": {"U1": u1_tr, "U2": u2_tr, "U3": u3_tr, "U4": u4_tr, "U5": u5_tr},
        "state_bytes_audit": state_bytes_audit,
        "stage_1_14_1": stage_1_14_1,
        "stage_1_14_2": stage_1_14_2,
        "f_best_val_1_14_2": f_best_val,
        "stage_1_14_3": stage_1_14_3,
        "rivals": {
            "0p-Majority": zero_floors["0p-Majority"],
            "0p-ActionMarginal": zero_floors["0p-ActionMarginal"],
            **rivals_seq,
        },
        "seed_val_winner": {
            "trunk": best_pair[0],
            "filter_alias": best_pair[1],
            "filter_actual": stage_1_14_3[best_pair[0]][best_pair[1]]["manager"],
            "val_composite": cand_val,
            "val_diff_vs_u0_f0": cand_val - u0_f0_val,
            "test_composite": cand_test,
            "test_diff_vs_u0_f0": cand_test - u0_f0_test,
        },
    }
