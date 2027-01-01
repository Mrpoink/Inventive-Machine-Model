"""Deterministic CPU unit and end-to-end smoke tests for IMM v1.42 Track N1 (Gate G-N1)."""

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
from imm_v1_42_overnight.ast_zero_crutch_v142 import (
    scan_python_file_v142,
    validate_preflight_math,
)
from imm_v1_42_overnight.track_n1_overwrite_hierarchy import (
    ARM_NAMES,
    DEFAULT_CORPUS_DIR,
    DEFAULT_TOK_PATH,
    ExactIdentitySPD8L1Block,
    SIGNED_BY_MODEL,
    _chunk_associative_exactid_step,
    build_preflight_math_n1,
    collect_disjoint_kv_vocab,
    compute_arm_o1_state_bytes,
    decoupled_key_subspace_deflation,
    enforce_strict_fp32_n1,
    main as n1_main,
)


def test_preflight_math_n1_valid() -> None:
    pf = build_preflight_math_n1()
    chk = validate_preflight_math(pf)
    assert chk["valid"] is True, f"Preflight invalid: {chk['errors']}"
    assert pf["track_id"] == "N1"
    assert pf["signed_by_model"] == SIGNED_BY_MODEL
    rl = pf["roofline"]
    assert rl["rtx_5070_bw_gb_s"] == 672.0
    assert rl["rtx_3060_bw_gb_s"] == 360.0
    for arm in ARM_NAMES:
        arm_rl = rl["per_arm"][arm]
        assert arm_rl["estimated_40m_minutes_5070"] <= 25.0
        assert arm_rl["estimated_40m_minutes_3060"] <= 25.0
        assert arm_rl["vram_budget_mib"]["total_peak_mib"] <= 8192.0


def test_exactid_unrouted_booths_zero_drift_1000_steps() -> None:
    enforce_strict_fp32_n1()
    torch.manual_seed(11)
    d_model = 64
    h_l1 = 2
    for n_booths in (16, 64):
        blk = ExactIdentitySPD8L1Block(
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
            # Force routing strictly onto booths 0 and 1 across all steps
            blk.router_centroids.zero_()
            blk.router_centroids[:, 0, 0] = 20.0
            blk.router_centroids[:, 1, 0] = 19.0
            blk.key_shift_logit.fill_(-20.0)

            mu0 = torch.randn(1, h_l1, n_booths, 8, dtype=torch.float32) * 0.25
            L0_mat = (
                torch.eye(8, dtype=torch.float32)
                .view(1, 1, 1, 8, 8)
                .expand(1, h_l1, n_booths, 8, 8)
                .clone()
            )
            L0_packed = pack_tril_d(L0_mat, 8)

            x_seq = torch.randn(1, 1024, d_model, dtype=torch.float32)
            # Ensure positive projection onto dimension 0 after LayerNorm
            x_seq[..., 0] = 8.0
            x_seq[..., 1] = -8.0
            valid = torch.ones(1, 1024, dtype=torch.bool)

            _, mu_f, L_f, _, _, _ = blk(x_seq, valid, mu_init=mu0, L_init=L0_packed)

            # Verify unrouted booths [2..n_booths-1] have bitwise 0.0 drift
            mu_drift = float((mu_f[:, :, 2:] - mu0[:, :, 2:]).abs().max().item())
            L_drift = float((L_f[:, :, 2:] - L0_packed[:, :, 2:]).abs().max().item())
            assert mu_drift == 0.0, f"NB={n_booths}: unrouted mu drifted by {mu_drift}"
            assert L_drift == 0.0, f"NB={n_booths}: unrouted L drifted by {L_drift}"

            # Verify routed booths [0..1] actually updated
            assert float((L_f[:, :, :2] - L0_packed[:, :, :2]).abs().max().item()) > 1e-4


def test_decoupled_deflation_pd_floor_and_orthogonal_preservation() -> None:
    enforce_strict_fp32_n1()
    torch.manual_seed(29)
    lambda_min = 1e-3
    d_dim = 8
    eye = torch.eye(d_dim, dtype=torch.float32)

    raw = torch.randn(2, 4, d_dim, d_dim, dtype=torch.float32) * 0.5
    lam = torch.matmul(raw, raw.transpose(-1, -2)) + 0.5 * eye

    for step in range(1000):
        if step % 3 == 0:
            _, eigvecs = torch.linalg.eigh(lam)
            k_hat = eigvecs[..., 0]
        else:
            k_hat = F.normalize(torch.randn(2, 4, d_dim, dtype=torch.float32), p=2, dim=-1)
        beta = torch.full((2, 4), 1.0, dtype=torch.float32)
        lam, L_erased = decoupled_key_subspace_deflation(lam, beta, k_hat, lambda_min=lambda_min, eye=eye)
        assert bool(torch.isfinite(lam).all())
        assert bool(torch.isfinite(L_erased).all())

    min_eig = float(torch.linalg.eigvalsh(lam).min().item())
    assert min_eig >= lambda_min * 0.9999, f"min_eig={min_eig} fell below lambda_min={lambda_min}"

    # Verify orthogonal direction u_B perp k_A is preserved cleanly
    k_A = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u_B = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    lam_test = eye * 2.0 + 3.0 * (u_B.unsqueeze(-1) * u_B.unsqueeze(-2)) + 4.0 * (k_A.unsqueeze(-1) * k_A.unsqueeze(-2))
    prec_B_before = float(u_B @ lam_test @ u_B)
    prec_A_before = float(k_A @ lam_test @ k_A)
    lam_after, _ = decoupled_key_subspace_deflation(
        lam_test, torch.tensor(0.9), k_A, lambda_min=lambda_min, eye=eye
    )
    prec_B_after = float(u_B @ lam_after @ u_B)
    prec_A_after = float(k_A @ lam_after @ k_A)
    assert abs(prec_B_after - prec_B_before) < 1e-5
    assert prec_A_after < 0.2 * prec_A_before

    # Verify non-power-of-2 chunk (c_len=7) associative scan executes cleanly with 0 faults
    b, c_len, h_l1, nb = 1, 7, 2, 8
    mu0 = torch.zeros(b, h_l1, nb, d_dim)
    Lp0 = pack_tril_d(eye.view(1, 1, 1, d_dim, d_dim).expand(b, h_l1, nb, d_dim, d_dim).clone(), d_dim)
    ro, dl, mh, al, mu_n, Lp_n, _ = _chunk_associative_exactid_step(
        torch.randn(b, c_len, h_l1, d_dim),
        torch.randn(b, c_len, h_l1, d_dim),
        F.normalize(torch.randn(b, c_len, h_l1, d_dim), dim=-1),
        F.normalize(torch.randn(b, c_len, h_l1, d_dim), dim=-1),
        torch.randn(b, c_len, h_l1, nb),
        torch.randn(b, c_len, h_l1, nb),
        torch.zeros(b, c_len, h_l1, nb),
        torch.ones(b, c_len, dtype=torch.bool),
        None,
        mu0,
        Lp0,
        torch.full((h_l1,), 2.0),
        torch.full((h_l1,), -1.0),
        torch.full((h_l1,), 2.0),
        torch.full((h_l1,), -1.0),
        torch.full((h_l1,), -3.0),
        torch.full((h_l1,), 2.0),
        torch.randn(h_l1, 2, d_dim),
        lambda_min,
        eye,
    )
    assert ro.shape == (b, c_len, h_l1, 2 * d_dim)
    assert bool(torch.isfinite(mu_n).all()) and bool(torch.isfinite(Lp_n).all())
    assert bool(torch.isfinite(dl).all()) and bool(torch.isfinite(mh).all()) and bool(torch.isfinite(al).all())
    L_unp = unpack_tril_d(Lp_n, d_dim, apply_softplus_diag=False)
    _, info = torch.linalg.cholesky_ex(torch.matmul(L_unp, L_unp.transpose(-1, -2)))
    assert int((info != 0).sum().item()) == 0


def test_cachestage_h150m_o1_state_bytes() -> None:
    cs = compute_arm_o1_state_bytes("Arm-CacheStage-64B")
    h150 = cs["h150m_equiv"]
    assert h150["total_o1_state_bytes"] == 7_490_964
    assert 7.0 <= h150["total_o1_state_mib"] <= 9.6
    assert 8.5 <= h150["unpacked_fp32_ceiling_mib"] <= 9.6

    l02x = compute_arm_o1_state_bytes("Arm-L0-2x")["h150m_equiv"]
    assert 9.4 <= l02x["total_o1_state_mib"] <= 9.7


def test_train_eval_entity_disjointness() -> None:
    if not DEFAULT_TOK_PATH.is_file():
        raise AssertionError(f"Missing tokenizer at {DEFAULT_TOK_PATH}")
    info = collect_disjoint_kv_vocab(DEFAULT_TOK_PATH)
    audit = info["disjointness_audit"]
    assert audit["disjoint"] is True
    assert audit["intersection_count"] == 0
    assert audit["train_entities_sha256"] != audit["eval_entities_sha256"]
    assert set(info["train_entity_ids"]).isdisjoint(set(info["eval_entity_ids"]))


def test_ast_zero_crutch_and_smoke_cli() -> None:
    n1_py = PY_SRC / "imm_v1_42_overnight" / "track_n1_overwrite_hierarchy.py"
    this_py = Path(__file__).resolve()
    v1 = scan_python_file_v142(n1_py)
    v2 = scan_python_file_v142(this_py)
    assert len(v1) == 0, f"AST violations in track_n1: {v1}"
    assert len(v2) == 0, f"AST violations in test_v1_42_n1: {v2}"

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rc = n1_main(
            [
                "--out-dir",
                str(out_dir),
                "--corpus-dir",
                str(DEFAULT_CORPUS_DIR),
                "--tok-path",
                str(DEFAULT_TOK_PATH),
                "--device",
                "cpu",
                "--smoke",
            ]
        )
        assert rc == 0
        pf_path = out_dir / "preflight_math_n1.json"
        rec_path = out_dir / "gate_g_n1_receipt.json"
        assert pf_path.is_file()
        assert rec_path.is_file()

        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        assert validate_preflight_math(pf)["valid"] is True
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        assert rec["gate"] == "G-N1"
        assert rec["signed_by_model"] == SIGNED_BY_MODEL
        assert rec["smoke_checks_passed"] is True
        assert set(rec["arms"].keys()) == set(ARM_NAMES)
        for arm in ARM_NAMES:
            ev = rec["arms"][arm]["eval_32k"]
            assert ev["cholesky_faults"] == 0
            assert ev["nan_count"] == 0
            assert "pp_gain_vs_baseline" in ev


def run_all() -> None:
    t0 = time.perf_counter()
    tests = [
        test_preflight_math_n1_valid,
        test_exactid_unrouted_booths_zero_drift_1000_steps,
        test_decoupled_deflation_pd_floor_and_orthogonal_preservation,
        test_cachestage_h150m_o1_state_bytes,
        test_train_eval_entity_disjointness,
        test_ast_zero_crutch_and_smoke_cli,
    ]
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)} TRACK N1 TESTS PASSED in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    run_all()
