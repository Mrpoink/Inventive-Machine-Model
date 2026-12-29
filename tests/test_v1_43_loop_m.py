"""Deterministic CPU unit and end-to-end smoke tests for IMM v1.43 Loop M (L0 <-> L1 Recovery)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from imm_v1_40_zero_crutch.triton_kernels_1_40 import pack_tril_d, unpack_tril_d
from imm_v1_42_overnight.track_n1_overwrite_hierarchy import (
    decoupled_key_subspace_deflation,
)
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    scan_python_file_v143,
    validate_preflight_math_v143,
    verify_structural_ast_diff,
)
from imm_v1_43_h780m.loop_m_l0_l1_recovery import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_TOK_PATH,
    DEFAULT_V142_N1_DIR,
    GENERATIONS,
    GenM1ExactIdL1Block,
    LoopMPureLM,
    SIGNED_BY_MODEL,
    apply_affine_semigroup_gap_bridge,
    bridge_states_across_gap,
    build_preflight_math_gen_m,
    collect_gap_semigroup,
    compose_affine_semigroup_step,
    decay_discounted_bayesian_merge_l1,
    diagnose_32k_confusion_matrix,
    enforce_strict_fp32_loop_m,
    evaluate_d1_decay_discounted_merge,
    harvest_v142_gen_m0,
    init_affine_semigroup_state,
    main as loop_m_main,
    vectorized_block_associative_exactid_chunk,
    verify_h780m_identity_warm_graft,
    verify_loop_m_ast_evolution,
    write_preflight_math_gen_m,
)


def _mini_cfg(n_booths: int = 8) -> dict[str, object]:
    return {
        "d_model": 64,
        "n_layers": 3,
        "l1_indices": [1],
        "h_rot": 2,
        "h_delta": 2,
        "d_head": 32,
        "h_l1": 2,
        "n_booths": n_booths,
        "spd_dim": 8,
        "d_ff": 128,
        "r_birth": 4,
        "e_ext_slots": 32,
        "vocab_size": 16384,
    }


def test_harvest_preflight_and_ast_diff_governance() -> None:
    with tempfile.TemporaryDirectory() as td:
        camp = Path(td)
        m0 = harvest_v142_gen_m0(
            v142_n1_dir=DEFAULT_V142_N1_DIR,
            campaign_dir=camp,
            write_ledger=True,
        )
        assert m0["generation"] == "Gen-M0"
        assert m0["signed_by_model"] == SIGNED_BY_MODEL
        assert (camp / "l0_l1_recovery_ledger.json").is_file()
        # Verify harvested receipts from v1.42 N1 when present on host
        if (DEFAULT_V142_N1_DIR / "arm_baseline_uniformdecay_receipt.json").is_file():
            assert "Baseline-UniformDecay" in m0["completed_arms"]
            assert m0["anchor_metrics"]["baseline_uniform_val_ppl"] > 10.0

        for gn in GENERATIONS:
            pf_path = write_preflight_math_gen_m(gn, camp)
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            chk = validate_preflight_math_v143(pf)
            assert chk["valid"] is True, f"{gn} preflight invalid: {chk['errors']}"
            assert pf["signed_by_model"] == SIGNED_BY_MODEL
            assert pf["roofline"]["estimated_12m_minutes_3060"] <= 20.0

    # Structural AST-diff gate: M0 -> M1..M5 and M2 -> M5 must pass, scalar nudge must be rejected
    evo = verify_loop_m_ast_evolution(GENERATIONS)
    assert evo["passed"] is True, f"AST evolution failed: {evo}"
    assert evo["checks"]["Gen-M5"]["vs_Gen-M0"]["passed"] is True
    assert evo["checks"]["Gen-M5"]["vs_Gen-M2"]["passed"] is True

    base_fn = (
        "def step_op(x, lr=0.001, gamma=0.95):\n"
        "    return x * gamma - lr * x\n"
    )
    scalar_tweak = (
        "def step_op(x, lr=0.0025, gamma=0.99):\n"
        "    return x * gamma - lr * x\n"
    )
    rej = verify_structural_ast_diff(base_fn, scalar_tweak)
    assert rej["scalar_only_rejected"] is True
    assert rej["passed"] is False


def test_gen_m1_exact_id_pd_floor_and_d1_merge_algebra() -> None:
    enforce_strict_fp32_loop_m()
    torch.manual_seed(17)
    d_model = 64
    h_l1 = 2
    n_booths = 16
    blk = GenM1ExactIdL1Block(
        d_model=d_model,
        h_l1=h_l1,
        n_booths=n_booths,
        d_ff=128,
        ckpt_stride=32,
        spd_dim=8,
        lambda_min=1e-3,
        use_commit_gate=False,
    )
    blk.eval()
    with torch.no_grad():
        blk.router_centroids.zero_()
        blk.router_centroids[:, 0, 0] = 20.0
        blk.router_centroids[:, 1, 0] = 19.0
        blk.key_shift_logit.fill_(-20.0)

        mu0 = torch.randn(1, h_l1, n_booths, 8, dtype=torch.float32) * 0.25
        L0_mat = torch.eye(8, dtype=torch.float32).view(1, 1, 1, 8, 8).expand(1, h_l1, n_booths, 8, 8).clone()
        L0_packed = pack_tril_d(L0_mat, 8)
        gb0 = torch.ones(1, h_l1, n_booths, dtype=torch.float32)

        x_seq = torch.randn(1, 256, d_model, dtype=torch.float32)
        x_seq[..., 0] = 8.0
        x_seq[..., 1] = -8.0
        valid = torch.ones(1, 256, dtype=torch.bool)

        _, mu_f, L_f, gb_f, _, _, _ = blk(x_seq, valid, mu_init=mu0, L_init=L0_packed, gamma_bar_init=gb0)

        # Unrouted booths [2..n_booths-1] hold exact 0.0 bitwise drift and gamma_bar == 1.0
        assert float((mu_f[:, :, 2:] - mu0[:, :, 2:]).abs().amax().item()) == 0.0
        assert float((L_f[:, :, 2:] - L0_packed[:, :, 2:]).abs().amax().item()) == 0.0
        assert float((gb_f[:, :, 2:] - 1.0).abs().amax().item()) == 0.0
        # Routed booths updated and accumulated decay retention < 1.0
        assert float((L_f[:, :, :2] - L0_packed[:, :, :2]).abs().amax().item()) > 1e-4
        assert bool((gb_f[:, :, :2] <= 1.0).all()) and bool((gb_f[:, :, :2] > 0.0).all())

    # Rank-1 deflation PD floor check (min_eig >= 1e-4)
    eye = torch.eye(8, dtype=torch.float32)
    raw = torch.randn(2, 4, 8, 8, dtype=torch.float32) * 0.4
    lam = torch.matmul(raw, raw.transpose(-1, -2)) + 0.25 * eye
    for step in range(250):
        k_hat = F.normalize(torch.randn(2, 4, 8, dtype=torch.float32), p=2, dim=-1)
        lam, L_er = decoupled_key_subspace_deflation(
            lam, torch.ones((2, 4), dtype=torch.float32), k_hat, lambda_min=1e-3, eye=eye
        )
        assert bool(torch.isfinite(L_er).all())
    min_eig = float(torch.linalg.eigvalsh(lam).amin().item())
    assert min_eig >= 1e-4, f"min_eig={min_eig} fell below 1e-4"

    # Decay-discounted D1 4-file merge algebra fixes uniform-decay prior over-subtraction
    d1_res = evaluate_d1_decay_discounted_merge(n_files=4, seed=43)
    assert d1_res["uniform_over_subtracted_negative"] is True
    assert d1_res["decay_discounted_min_eig"] >= 1e-4
    assert d1_res["cholesky_faults"] == 0
    assert d1_res["multi_file_recall_retention_pct"] == 100.0
    assert d1_res["passed"] is True


def test_gen_m2_zero_drift_warm_graft_and_arch_ledger() -> None:
    enforce_strict_fp32_loop_m()
    torch.manual_seed(23)
    with tempfile.TemporaryDirectory() as td:
        camp = Path(td)
        cfg = _mini_cfg(n_booths=8)
        trunk = LoopMPureLM("Gen-M1", cfg=cfg, chunk_size=32, l1_chunk_size=16, device="cpu")
        trunk_ckpt = camp / "mini_trunk.pt"
        torch.save({"state_dict": trunk.state_dict(), "config": cfg}, trunk_ckpt)

        cand_m2 = LoopMPureLM("Gen-M2", cfg=cfg, chunk_size=32, l1_chunk_size=16, device="cpu")
        for bridge in cand_m2.l1_to_l0_bridges.values():
            assert float(bridge.W_rec_out.weight.abs().amax().item()) == 0.0

        graft_res = verify_h780m_identity_warm_graft(
            trunk_ckpt, cand_m2, corpus_dir=DEFAULT_CORPUS_DIR, campaign_dir=camp, smoke=True
        )
        assert graft_res["compatible"] is True
        assert graft_res["hot_graft_ready"] is True
        assert abs(float(graft_res["ppl_drift_pct"])) == 0.0, f"Expected 0.000% drift, got {graft_res}"

        ledger = json.loads((camp / "l0_l1_recovery_ledger.json").read_text(encoding="utf-8"))
        assert ledger["hot_graft_ready"] is True

        # Shape-incompatible discovery (64 booths vs 8 booths) logs cleanly to v143_nextgen_arch_ledger.json
        cand_64b = LoopMPureLM("Gen-M2", cfg=_mini_cfg(n_booths=64), chunk_size=32, l1_chunk_size=16, device="cpu")
        incompat_res = verify_h780m_identity_warm_graft(
            trunk_ckpt, cand_64b, corpus_dir=DEFAULT_CORPUS_DIR, campaign_dir=camp, smoke=True
        )
        assert incompat_res["compatible"] is False
        assert incompat_res["hot_graft_ready"] is False
        assert (camp / "v143_nextgen_arch_ledger.json").is_file()


def test_gen_m3_p_l0_drop_gradient_flow_and_gen_m4_confusion() -> None:
    enforce_strict_fp32_loop_m()
    torch.manual_seed(31)
    cfg = _mini_cfg(n_booths=8)
    m3 = LoopMPureLM("Gen-M3", cfg=cfg, p_l0_drop=0.25, chunk_size=32, l1_chunk_size=16, device="cpu")
    m3.train()

    toks = torch.randint(12, 512, (2, 65), dtype=torch.long)
    inp = toks[:, :-1]
    tgt = toks[:, 1:]
    qm = torch.zeros_like(inp, dtype=torch.bool)
    qm[:, -4:] = True
    # Force active L0 drop on span so gradients flow directly through L1 and L1->L0 bridge
    l0_drop_gate = torch.zeros((2, 64), dtype=torch.float32)
    l0_reset_mask = torch.ones((2, 64), dtype=torch.bool)

    m3.zero_grad(set_to_none=True)
    _, out = m3.forward_stateful(
        inp,
        l0_reset_mask=l0_reset_mask,
        l0_drop_gate=l0_drop_gate,
        targets=tgt,
        query_mask=qm,
        debug_fp32=True,
        return_logits=False,
    )
    loss = out["ce_lm"] + 2.0 * out["ce_query"] + out["orth_loss"]
    loss.backward()

    l1_blk = m3.layers[1]
    l1_grad_norm = float(
        sum(p.grad.pow(2).sum().item() for p in l1_blk.parameters() if p.grad is not None) ** 0.5
    )
    bridge_0 = m3.l1_to_l0_bridges["0"]
    bridge_2 = m3.l1_to_l0_bridges["2"]
    bridge_grad_norm = float(
        sum(
            p.grad.pow(2).sum().item()
            for br in (bridge_0, bridge_2)
            for p in br.parameters()
            if p.grad is not None
        )
        ** 0.5
    )
    assert l1_grad_norm > 0.0, "L1 received zero gradient under p_l0_drop"
    assert bridge_grad_norm > 0.0, "L1->L0 bridge received zero gradient under p_l0_drop"
    assert float(bridge_2.W_rec_out.weight.grad.abs().amax().item()) > 0.0

    # Verify Gen-M4 Cayley orthogonality & confusion matrix diagnostic
    m4 = LoopMPureLM("Gen-M4", cfg=cfg, p_l0_drop=0.25, chunk_size=32, l1_chunk_size=16, device="cpu")
    l1_m4 = m4.layers[1]
    assert l1_m4.orth_key_proj is not None
    q_r = l1_m4.orth_key_proj._cayley_orthogonal(l1_m4.orth_key_proj.w_skew_read.float())
    eye_8 = torch.eye(8, dtype=torch.float32).unsqueeze(0)
    assert float((torch.matmul(q_r, q_r.transpose(-1, -2)) - eye_8).abs().amax().item()) < 1e-6

    diag_res = diagnose_32k_confusion_matrix(
        [
            {"v1": 10, "v2": 11, "v3": 12, "pred_tok": 12, "correct": True, "booth_collision": False, "write_alpha_v3": 0.9},
            {"v1": 10, "v2": 11, "v3": 12, "pred_tok": 10, "correct": False, "booth_collision": False, "write_alpha_v3": 0.8},
            {"v1": 10, "v2": 11, "v3": 12, "pred_tok": 99, "correct": False, "booth_collision": False, "write_alpha_v3": 0.02},
            {"v1": 10, "v2": 11, "v3": 12, "pred_tok": 99, "correct": False, "booth_collision": True, "write_alpha_v3": 0.8},
            {"v1": 10, "v2": 11, "v3": 12, "pred_tok": 99, "correct": False, "booth_collision": False, "write_alpha_v3": 0.8},
        ]
    )
    assert diag_res["error_counts"]["stale_v1_v2_intrusion"] == 1
    assert diag_res["error_counts"]["missed_write_prior_fallback"] == 1
    assert diag_res["error_counts"]["router_booth_collision"] == 1
    assert diag_res["error_counts"]["l0_interference"] == 1


def test_gen_m5_4k_cross_gap_affine_semigroup_autograd_and_warm_graft() -> None:
    """Mandatory 4k-gap CPU autograd proof: Semigroup no_grad bridge vs Full Unrolled Autograd."""
    enforce_strict_fp32_loop_m()
    torch.manual_seed(53)

    d_model = 64
    h_l1 = 2
    n_booths = 8
    d_booth = 8
    gap_len = 4096
    chunk_stride = 64

    # 1. Exact L1 4,096-token distractor gap proof (write -> 4k gap -> query)
    blk_full = GenM1ExactIdL1Block(
        d_model=d_model,
        h_l1=h_l1,
        n_booths=n_booths,
        d_ff=128,
        ckpt_stride=chunk_stride,
        spd_dim=d_booth,
        lambda_min=1e-3,
        use_commit_gate=False,
    )
    blk_full.train()
    with torch.no_grad():
        # Orthogonal booth directions: write/query hit booths {0,1}; 4k distractors hit booths {2..7}
        blk_full.router_centroids.zero_()
        for bi in range(n_booths):
            blk_full.router_centroids[:, bi, bi] = 24.0
        blk_full.key_shift_logit.fill_(-20.0)
        blk_full.b_m.fill_(-0.5)
        blk_full.b_beta.fill_(-0.5)
        blk_full.z_erase.fill_(-1.5)

    blk_sg = copy.deepcopy(blk_full)

    # Write sequence (16 tokens) routing strictly to booths {0, 1}
    h_w_base = torch.randn(1, 16, d_model, dtype=torch.float32) * 0.2
    h_w_base[..., :n_booths] = 0.0
    h_w_base[..., 0] = 6.0
    h_w_base[..., 1] = 5.5
    v_w = torch.ones(1, 16, dtype=torch.bool)

    # 4,096-token distractor sequence routing across booths {2..7} with active rank-1 deflation
    h_gap = torch.randn(1, gap_len, d_model, dtype=torch.float32) * 0.25
    h_gap[..., :n_booths] = 0.0
    slot_ids = (torch.arange(gap_len) % (n_booths - 2)) + 2
    for t_i in range(gap_len):
        b_id = int(slot_ids[t_i].item())
        b_id2 = ((b_id - 2 + 1) % (n_booths - 2)) + 2
        h_gap[0, t_i, b_id] = 6.0
        h_gap[0, t_i, b_id2] = 5.5
    v_gap = torch.ones(1, gap_len, dtype=torch.bool)

    # Query sequence (4 tokens) reading booths {0, 1}
    h_q = torch.randn(1, 4, d_model, dtype=torch.float32) * 0.2
    h_q[..., :n_booths] = 0.0
    h_q[..., 0] = 6.0
    h_q[..., 1] = 5.5
    v_q = torch.ones(1, 4, dtype=torch.bool)

    # --- Path A: Full Unrolled Autograd across entire 4,096-token distractor gap ---
    h_w_full = h_w_base.clone().requires_grad_(True)
    _, mu_w_f, L_w_f, gb_w_f, _, _, _ = blk_full(h_w_full, v_w)
    _, mu_pre_q_full, L_pre_q_full, _, _, _, _ = blk_full(
        h_gap, v_gap, mu_init=mu_w_f, L_init=L_w_f, gamma_bar_init=gb_w_f
    )
    L_mat_pre_q_full = unpack_tril_d(L_pre_q_full, d_booth, apply_softplus_diag=False)
    lam_pre_q_full = 0.5 * (
        torch.matmul(L_mat_pre_q_full, L_mat_pre_q_full.transpose(-1, -2))
        + torch.matmul(L_mat_pre_q_full, L_mat_pre_q_full.transpose(-1, -2)).transpose(-1, -2)
    )
    eta_pre_q_full = torch.matmul(lam_pre_q_full, mu_pre_q_full.unsqueeze(-1)).squeeze(-1)

    h_out_full, _, _, _, ro_q_full, _, _ = blk_full(
        h_q, v_q, mu_init=mu_pre_q_full, L_init=L_pre_q_full
    )
    loss_full = (h_out_full[:, -1, :].pow(2).sum() + ro_q_full[:, -1, :].pow(2).sum())
    loss_full.backward()

    # --- Path B: Affine-Semigroup no_grad Gap Transport + Bridge outside no_grad ---
    h_w_sg = h_w_base.clone().requires_grad_(True)
    _, mu_w_sg, L_w_sg, gb_w_sg, _, _, _ = blk_sg(h_w_sg, v_w)

    with torch.no_grad():
        _, _, _, _, _, _, _ = blk_sg(
            h_gap,
            v_gap,
            mu_init=mu_w_sg.clone(),
            L_init=L_w_sg.clone(),
            gamma_bar_init=gb_w_sg.clone(),
            collect_semigroup=True,
        )
        assert blk_sg._last_semigroup_gap is not None
        sg_acc = blk_sg._last_semigroup_gap

    # Confirm distractors actually exercised non-identity semigroup on booths {2..7}
    assert bool(sg_acc["any_routed_gap"][:, :, 2:].all())
    assert float((sg_acc["M_P_gap"][:, :, 2:] - torch.eye(d_booth)).abs().amax().item()) > 1e-2
    assert float(sg_acc["dLambda_gap"][:, :, 2:].abs().amax().item()) > 1e-2

    # Bridge OUTSIDE no_grad()
    mu_pre_q_sg, L_pre_q_sg, _, lam_pre_q_sg, eta_pre_q_sg = apply_affine_semigroup_gap_bridge(
        mu_w_sg, L_w_sg, gb_w_sg, sg_acc, spd_dim=d_booth
    )
    h_out_sg, _, _, _, ro_q_sg, _, _ = blk_sg(
        h_q, v_q, mu_init=mu_pre_q_sg, L_init=L_pre_q_sg
    )
    loss_sg = (h_out_sg[:, -1, :].pow(2).sum() + ro_q_sg[:, -1, :].pow(2).sum())
    loss_sg.backward()

    # 1. Forward (Lambda_pre_q, eta_pre_q) match across ALL 8 booths <= 1e-5
    lam_fwd_err = float((lam_pre_q_sg - lam_pre_q_full).abs().amax().item())
    eta_fwd_err = float((eta_pre_q_sg - eta_pre_q_full).abs().amax().item())
    assert lam_fwd_err <= 1e-5, f"Lambda_pre_q max_abs_err={lam_fwd_err} > 1e-5"
    assert eta_fwd_err <= 1e-5, f"eta_pre_q max_abs_err={eta_fwd_err} > 1e-5"

    # 2. Backward gradients on write-chunk inputs, w_m, write-gate, key/value, & Top-2 router weights
    #    are STRICTLY NONZERO and match Full Unrolled Autograd within <= 1e-5
    assert h_w_sg.grad is not None and h_w_full.grad is not None
    assert float(h_w_sg.grad.abs().amax().item()) > 1e-6
    assert float((h_w_sg.grad - h_w_full.grad).abs().amax().item()) <= 1e-5

    grad_checks = {
        "w_m_raw": (blk_sg.w_m_raw.grad, blk_full.w_m_raw.grad),
        "b_m_write_gate": (blk_sg.b_m.grad, blk_full.b_m.grad),
        "write_scale_raw": (blk_sg.write_scale_raw.grad, blk_full.write_scale_raw.grad),
        "key_proj": (blk_sg.key_proj.weight.grad, blk_full.key_proj.weight.grad),
        "key_prev_proj": (blk_sg.key_prev_proj.weight.grad, blk_full.key_prev_proj.weight.grad),
        "in_proj_value": (blk_sg.in_proj.weight.grad, blk_full.in_proj.weight.grad),
        "v_slot2_proj": (blk_sg.v_slot2_proj.weight.grad, blk_full.v_slot2_proj.weight.grad),
        "router_centroids": (blk_sg.router_centroids.grad, blk_full.router_centroids.grad),
    }
    for pname, (g_sg, g_full) in grad_checks.items():
        assert g_sg is not None and g_full is not None, f"Missing grad for {pname}"
        g_norm = float(g_sg.abs().amax().item())
        g_err = float((g_sg - g_full).abs().amax().item())
        assert g_norm > 1e-6, f"Zero grad for {pname}: {g_norm}"
        assert g_err <= 1e-5, f"Grad mismatch for {pname}: max_abs_err={g_err} > 1e-5"

    # 3. Full LoopMPureLM("Gen-M5") 4k gap + L0 wipe end-to-end check
    cfg = _mini_cfg(n_booths=8)
    m_full = LoopMPureLM("Gen-M5", cfg=cfg, chunk_size=32, l1_chunk_size=64, device="cpu")
    m_full.train()
    with torch.no_grad():
        for br in m_full.l1_to_l0_bridges.values():
            torch.nn.init.normal_(br.W_rec_out.weight, mean=0.0, std=0.05)
    m_sg = copy.deepcopy(m_full)

    w_toks = torch.randint(12, 200, (1, 16), dtype=torch.long)
    g_toks = torch.randint(200, 500, (1, gap_len), dtype=torch.long)
    q_toks = torch.tensor([[1, 42, 3]], dtype=torch.long)

    _, ow_f = m_full.forward_stateful(w_toks, debug_fp32=True, return_logits=False)
    og_f = ow_f
    for ptr in range(0, gap_len, 512):
        _, og_f = m_full.forward_stateful(
            g_toks[:, ptr : ptr + 512],
            layer_states=og_f["layer_states"],
            conv_ring_init=og_f["conv_ring"],
            h_pool_init=og_f["h_pool_final"],
            debug_fp32=True,
            return_logits=False,
        )
    L_m_f = unpack_tril_d(og_f["layer_states"][1][1], d_booth, apply_softplus_diag=False)
    lam_m_f = 0.5 * (torch.matmul(L_m_f, L_m_f.transpose(-1, -2)) + torch.matmul(L_m_f, L_m_f.transpose(-1, -2)).transpose(-1, -2))
    eta_m_f = torch.matmul(lam_m_f, og_f["layer_states"][1][0].unsqueeze(-1)).squeeze(-1)

    wiped_f = tuple(
        ls if li in m_full.l1_indices else tuple(torch.zeros_like(t) for t in ls)
        for li, ls in enumerate(og_f["layer_states"])
    )
    q_log_f, _ = m_full.forward_stateful(
        q_toks,
        layer_states=wiped_f,
        conv_ring_init=torch.zeros_like(og_f["conv_ring"]),
        h_pool_init=og_f["h_pool_final"],
        debug_fp32=True,
        return_logits=True,
    )
    assert q_log_f is not None
    F.cross_entropy(q_log_f[:, -1, :], torch.tensor([77], dtype=torch.long)).backward()

    _, ow_s = m_sg.forward_stateful(w_toks, debug_fp32=True, return_logits=False)
    g_st_s, g_conv_s, g_pool_s, g_sg_s = collect_gap_semigroup(
        m_sg,
        g_toks,
        ow_s["layer_states"],
        ow_s["conv_ring"],
        ow_s["h_pool_final"],
        chunk_len=512,
        debug_fp32=True,
    )
    bridged_s, nat_s = bridge_states_across_gap(
        m_sg, ow_s["layer_states"], g_st_s, g_sg_s, wipe_l0=True
    )
    lam_m_s, eta_m_s = nat_s[1]
    assert float((lam_m_s - lam_m_f).abs().amax().item()) <= 1e-5
    assert float((eta_m_s - eta_m_f).abs().amax().item()) <= 1e-5

    q_log_s, _ = m_sg.forward_stateful(
        q_toks,
        layer_states=bridged_s,
        conv_ring_init=torch.zeros_like(g_conv_s),
        h_pool_init=g_pool_s,
        debug_fp32=True,
        return_logits=True,
    )
    assert q_log_s is not None
    F.cross_entropy(q_log_s[:, -1, :], torch.tensor([77], dtype=torch.long)).backward()

    l1_s = m_sg.layers[1]
    assert isinstance(l1_s, GenM1ExactIdL1Block)
    assert float(l1_s.w_m_raw.grad.abs().amax().item()) > 0.0
    assert float(l1_s.router_centroids.grad.abs().amax().item()) > 0.0
    assert float(m_sg.l1_to_l0_bridges["2"].W_rec_out.weight.grad.abs().amax().item()) > 0.0

    # 3b. Non-trivial OVERLAPPING routed booths (M_P_gap != I, dLambda_gap != 0, deta_gap != 0)
    # Proves exact <= 1e-5 forward AND exact <= 1e-5 linear-transport backward parity via multi-chunk
    # semigroup associativity under 100% booth collision on {0, 1} (while intentionally detaching
    # O(T_gap) state-dependent distractor gate coefficients inside no_grad()).
    torch.manual_seed(14351)
    blk_ov = GenM1ExactIdL1Block(
        d_model=d_model,
        h_l1=h_l1,
        n_booths=n_booths,
        d_ff=128,
        ckpt_stride=chunk_stride,
        spd_dim=d_booth,
        lambda_min=1e-3,
        use_commit_gate=False,
    )
    blk_ov.load_state_dict(blk_full.state_dict())
    blk_ov.train()
    h_w_ov_a = h_w_base.clone().requires_grad_(True)
    _, mu_w_a, L_w_a, gb_w_a, _, _, _ = blk_ov(h_w_ov_a, v_w)

    # 4 consecutive 16-token overlapping gap chunks (64 steps total) all hitting booths {0, 1}
    n_ov_chunks = 4
    ov_chunks_h: list[torch.Tensor] = []
    ov_chunks_v: list[torch.Tensor] = []
    for _ in range(n_ov_chunks):
        hc = torch.randn(1, 16, d_model, dtype=torch.float32) * 0.25
        hc[..., :n_booths] = 0.0
        hc[..., 0] = 6.0
        hc[..., 1] = 5.5
        ov_chunks_h.append(hc)
        ov_chunks_v.append(torch.ones(1, 16, dtype=torch.bool))

    # Collect per-chunk semigroups inside torch.no_grad() and compose into single sg_ov
    mu_tr, L_tr, gb_tr = mu_w_a.detach(), L_w_a.detach(), gb_w_a.detach()
    sg_chunks: list[dict[str, torch.Tensor]] = []
    sg_ov = init_affine_semigroup_state(1, h_l1, n_booths, d_booth, torch.device("cpu"))
    with torch.no_grad():
        for hc, vc in zip(ov_chunks_h, ov_chunks_v):
            _, mu_tr, L_tr, gb_tr, _, _, _ = blk_ov(
                hc,
                vc,
                mu_init=mu_tr,
                L_init=L_tr,
                gamma_bar_init=gb_tr,
                collect_semigroup=True,
            )
            sg_c = blk_ov._last_semigroup_gap
            assert sg_c is not None
            sg_chunks.append({k: v.clone() for k, v in sg_c.items()})
            sg_ov = compose_affine_semigroup_step(
                sg_ov,
                {
                    "A_lam": sg_c["M_P_gap"],
                    "B_lam": sg_c["dLambda_gap"],
                    "A_eta": sg_c["M_eta_gap"],
                    "c_eta": sg_c["deta_gap"],
                    "g_step": sg_c["g_gap"],
                    "any_routed": sg_c["any_routed_gap"],
                },
            )
    mu_ref_ov, L_ref_ov = mu_tr, L_tr

    eye8 = torch.eye(d_booth, dtype=torch.float32)
    assert float((sg_ov["M_P_gap"][:, :, :2] - eye8).abs().amax().item()) > 0.05, "Expected non-identity M_P_gap on overlap"
    assert float(sg_ov["dLambda_gap"][:, :, :2].abs().amax().item()) > 0.05, "Expected non-zero dLambda_gap on overlap"
    assert float(sg_ov["deta_gap"][:, :, :2].abs().amax().item()) > 0.01, "Expected non-zero deta_gap on overlap"

    # Path A: Single composed semigroup bridge outside no_grad()
    mu_br_ov, L_br_ov, _, lam_br_ov, eta_br_ov = apply_affine_semigroup_gap_bridge(
        mu_w_a, L_w_a, gb_w_a, sg_ov, spd_dim=d_booth
    )
    L_ref_mat = unpack_tril_d(L_ref_ov, d_booth, apply_softplus_diag=False)
    lam_ref_ov = 0.5 * (
        torch.matmul(L_ref_mat, L_ref_mat.transpose(-1, -2))
        + torch.matmul(L_ref_mat, L_ref_mat.transpose(-1, -2)).transpose(-1, -2)
    )
    eta_ref_ov = torch.matmul(lam_ref_ov, mu_ref_ov.unsqueeze(-1)).squeeze(-1)
    assert float((lam_br_ov - lam_ref_ov).abs().amax().item()) <= 1e-5
    assert float((eta_br_ov - eta_ref_ov).abs().amax().item()) <= 1e-5
    assert float((mu_br_ov - mu_ref_ov).abs().amax().item()) <= 1e-5

    # Path B: Unrolled 4-chunk sequential affine-transport autograd reference
    h_w_ov_b = h_w_base.clone().requires_grad_(True)
    blk_ov_b = GenM1ExactIdL1Block(
        d_model=d_model,
        h_l1=h_l1,
        n_booths=n_booths,
        d_ff=128,
        ckpt_stride=chunk_stride,
        spd_dim=d_booth,
        lambda_min=1e-3,
        use_commit_gate=False,
    )
    blk_ov_b.load_state_dict(blk_ov.state_dict())
    blk_ov_b.train()
    _, mu_cur, L_cur, gb_cur, _, _, _ = blk_ov_b(h_w_ov_b, v_w)
    lam_cur = lam_br_ov.detach()
    for sg_c in sg_chunks:
        mu_cur, L_cur, gb_cur, lam_cur, _ = apply_affine_semigroup_gap_bridge(
            mu_cur, L_cur, gb_cur, sg_c, spd_dim=d_booth
        )

    w_probe = torch.randn_like(mu_br_ov)
    loss_br_ov = (mu_br_ov * w_probe).sum() + 0.1 * (lam_br_ov.diagonal(dim1=-2, dim2=-1)).sum()
    loss_un_ov = (mu_cur * w_probe).sum() + 0.1 * (lam_cur.diagonal(dim1=-2, dim2=-1)).sum()
    loss_br_ov.backward()
    loss_un_ov.backward()
    assert float((h_w_ov_a.grad - h_w_ov_b.grad).abs().amax().item()) <= 1e-5
    assert float((blk_ov.w_m_raw.grad - blk_ov_b.w_m_raw.grad).abs().amax().item()) <= 1e-5
    assert float((blk_ov.router_centroids.grad - blk_ov_b.router_centroids.grad).abs().amax().item()) <= 1e-5
    assert float(blk_ov.w_m_raw.grad.abs().amax().item()) > 0.0

    # 3c. Adversarial near-singular SPD jitter guard check on apply_affine_semigroup_gap_bridge
    sg_bad = {k: v.clone() for k, v in sg_ov.items()}
    sg_bad["M_P_gap"].zero_()
    sg_bad["dLambda_gap"].zero_()
    mu_safe, L_safe, _, lam_safe, _ = apply_affine_semigroup_gap_bridge(
        mu_w_a.detach(), L_w_a.detach(), gb_w_a.detach(), sg_bad, spd_dim=d_booth
    )
    assert torch.isfinite(mu_safe).all() and torch.isfinite(L_safe).all() and torch.isfinite(lam_safe).all()

    # 4. Gen-M5 H_780M Step-0 Identity Warm-Graft check (0.000% <= +0.25% drift)
    with tempfile.TemporaryDirectory() as td:
        camp = Path(td)
        trunk = LoopMPureLM("Gen-M1", cfg=cfg, chunk_size=32, l1_chunk_size=16, device="cpu")
        trunk_ckpt = camp / "mini_trunk.pt"
        torch.save({"state_dict": trunk.state_dict(), "config": cfg}, trunk_ckpt)

        cand_m5 = LoopMPureLM("Gen-M5", cfg=cfg, chunk_size=32, l1_chunk_size=16, device="cpu")
        for bridge in cand_m5.l1_to_l0_bridges.values():
            assert float(bridge.W_rec_out.weight.abs().amax().item()) == 0.0

        graft_m5 = verify_h780m_identity_warm_graft(
            trunk_ckpt, cand_m5, corpus_dir=DEFAULT_CORPUS_DIR, campaign_dir=camp, smoke=True
        )
        assert graft_m5["compatible"] is True
        assert graft_m5["hot_graft_ready"] is True
        assert abs(float(graft_m5["ppl_drift_pct"])) == 0.0

        pf_m5_path = write_preflight_math_gen_m("Gen-M5", camp)
        pf_m5 = json.loads(pf_m5_path.read_text(encoding="utf-8"))
        assert validate_preflight_math_v143(pf_m5)["valid"] is True


def test_ast_scan_and_smoke_cli_end_to_end() -> None:
    loop_m_py = PY_SRC / "imm_v1_43_h780m" / "loop_m_l0_l1_recovery.py"
    this_py = Path(__file__).resolve()
    v1 = scan_python_file_v143(loop_m_py)
    v2 = scan_python_file_v143(this_py)
    assert len(v1) == 0, f"AST violations in loop_m_l0_l1_recovery.py: {v1}"
    assert len(v2) == 0, f"AST violations in test_v1_43_loop_m.py: {v2}"

    with tempfile.TemporaryDirectory() as td:
        camp = Path(td)
        rc = loop_m_main(
            [
                "--gen",
                "all",
                "--device",
                "cpu",
                "--tokens",
                "128",
                "--smoke",
                "--campaign-dir",
                str(camp),
                "--v142-n1-dir",
                str(DEFAULT_V142_N1_DIR),
                "--corpus-dir",
                str(DEFAULT_CORPUS_DIR),
                "--tok-path",
                str(DEFAULT_TOK_PATH),
            ]
        )
        assert rc == 0
        ledger_path = camp / "l0_l1_recovery_ledger.json"
        assert ledger_path.is_file()
        assert (camp / "v143_nextgen_arch_ledger.json").is_file()
        for gn in GENERATIONS:
            slug = gn.lower().replace("-", "_")
            assert (camp / f"preflight_math_{slug}.json").is_file()
            assert (camp / f"receipt_{slug}.json").is_file()

        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        assert ledger["signed_by_model"] == SIGNED_BY_MODEL
        assert "Gen-M0" in ledger["generations"]
        for gn in GENERATIONS:
            assert gn in ledger["generations"]
            ev = ledger["generations"][gn]["eval_32k"]
            assert ev["cholesky_faults"] == 0
            assert ev["nan_count"] == 0
            assert "post_l0_wipe_recovery_pct" in ev
            assert "confusion_matrix" in ev
        assert ledger["hot_graft_ready"] is True
        assert abs(float(ledger["warm_graft_verification"]["ppl_drift_pct"])) <= 0.25


def run_all() -> None:
    t0 = time.perf_counter()
    tests = [
        test_harvest_preflight_and_ast_diff_governance,
        test_gen_m1_exact_id_pd_floor_and_d1_merge_algebra,
        test_gen_m2_zero_drift_warm_graft_and_arch_ledger,
        test_gen_m3_p_l0_drop_gradient_flow_and_gen_m4_confusion,
        test_gen_m5_4k_cross_gap_affine_semigroup_autograd_and_warm_graft,
        test_ast_scan_and_smoke_cli_end_to_end,
    ]
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)} LOOP M TESTS PASSED in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    run_all()
