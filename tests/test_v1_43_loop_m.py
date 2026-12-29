"""Deterministic CPU unit and end-to-end smoke tests for IMM v1.43 Loop M (L0 <-> L1 Recovery)."""

from __future__ import annotations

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
    build_preflight_math_gen_m,
    decay_discounted_bayesian_merge_l1,
    diagnose_32k_confusion_matrix,
    enforce_strict_fp32_loop_m,
    evaluate_d1_decay_discounted_merge,
    harvest_v142_gen_m0,
    main as loop_m_main,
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

    # Structural AST-diff gate: M0 -> M1/M2/M3/M4 must pass, scalar nudge must be rejected
    evo = verify_loop_m_ast_evolution(GENERATIONS)
    assert evo["passed"] is True, f"AST evolution failed: {evo}"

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
        test_ast_scan_and_smoke_cli_end_to_end,
    ]
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)} LOOP M TESTS PASSED in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    run_all()
