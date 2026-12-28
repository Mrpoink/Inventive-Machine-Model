"""CPU unit and integration tests for IMM v1.41 Pillar III (Track C1 / Gate G-C1)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch

ROOT = Path(__file__).resolve().parents[1]
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from imm_v1_40_zero_crutch.triton_kernels_1_40 import pack_tril_d
from imm_v1_41_inhouse.ast_zero_crutch_v141 import scan_directory
from imm_v1_41_inhouse.track_c1_longctx_spd8 import (
    DEFAULT_TOK_PATH,
    MahalanobisDeltaSPD8Cabinet,
    SIGNED_BY_MODEL,
    enforce_strict_fp32_v141,
    main as c1_main,
    pd_cholesky_floor_downdate,
)


def test_ast_zero_crutch_v141_zero_violations() -> None:
    res = scan_directory(PY_SRC / "imm_v1_41_inhouse")
    assert res["passed"] is True, f"AST violations found: {res['violations']}"
    assert res["violations_count"] == 0


def test_pd_cholesky_1000_adversarial_downdates() -> None:
    enforce_strict_fp32_v141()
    torch.manual_seed(101)
    lambda_min = 1e-3
    b_shape = (2, 4)
    d = 8
    eye = torch.eye(d, dtype=torch.float32)

    raw = torch.randn(*b_shape, d, d, dtype=torch.float32) * 0.5
    lam = torch.matmul(raw, raw.transpose(-1, -2)) + 0.5 * eye

    for step in range(1000):
        # Alternate smallest eigenvector direction and random unit vectors
        if step % 3 == 0:
            _, eigvecs = torch.linalg.eigh(lam)
            u_k = eigvecs[..., 0]
        else:
            u_k = torch.randn(*b_shape, d, dtype=torch.float32)
            u_k = u_k / (u_k.norm(dim=-1, keepdim=True) + 1e-6)
        beta = torch.full(b_shape, 0.99, dtype=torch.float32)
        lam, L_next, _, _, _ = pd_cholesky_floor_downdate(
            lam, beta, u_k, lambda_min=lambda_min, eps=1e-6, eye=eye
        )
        assert bool(torch.isfinite(lam).all()), f"Non-finite Lambda at step {step}"
        assert bool(torch.isfinite(L_next).all()), f"Non-finite Cholesky at step {step}"

    min_eig = float(torch.linalg.eigvalsh(lam).min().item())
    assert min_eig >= lambda_min, f"min_eig={min_eig} fell below lambda_min={lambda_min}"
    chol = torch.linalg.cholesky(lam)
    assert bool(torch.isfinite(chol).all())


def test_orthogonal_fact_preservation_under_overwrite() -> None:
    enforce_strict_fp32_v141()
    torch.manual_seed(202)
    d_model = 64
    d_booth = 8
    cab = MahalanobisDeltaSPD8Cabinet(
        d_model=d_model,
        h_l1=2,
        n_booths=4,
        d_ff=256,
        ckpt_stride=64,
        spd_dim=d_booth,
        seq_window=128,
        lambda_min=1e-3,
        lambda_orth=0.05,
    )
    cab.post_init_c1(lm_causal_shift=False)

    with torch.no_grad():
        cab.eval()
        # Construct orthonormal key mapping on dimensions [0..7] for head 0 so x_A perp x_B -> u_A perp u_B
        cab.key_proj.weight.zero_()
        cab.key_proj.weight[:d_booth, :d_booth].copy_(torch.eye(d_booth))
        cab.key_proj.weight[d_booth:, :d_booth].copy_(torch.eye(d_booth))
        cab.key_proj.bias.zero_()
        cab.key_prev_proj.weight.zero_()
        cab.key_prev_proj.bias.zero_()
        cab.key_shift_logit.fill_(-20.0)

        cab.w_m_raw.fill_(6.0)
        cab.b_m.fill_(4.0)
        cab.beta_logit.fill_(8.0)
        cab.write_scale_raw.fill_(10.0)

        cab.in_proj.weight.zero_()
        cab.in_proj.bias.zero_()
        cab.router_centroids.zero_()
        cab.router_centroids[:, 0, 16] = 10.0
        cab.in_proj.weight[:d_booth, 8:16].copy_(torch.eye(d_booth))
        cab.in_proj.weight[d_booth : 2 * d_booth, 8:16].copy_(torch.eye(d_booth))

        # Zero-mean orthogonal inputs so LayerNorm keeps u_A perp u_B strictly orthogonal
        x_A = torch.zeros(1, 1, d_model, dtype=torch.float32)
        x_A[0, 0, 0] = 4.0
        x_A[0, 0, 1] = -4.0
        x_A[0, 0, 16] = 4.0
        x_A[0, 0, 17] = -4.0
        x_A[0, 0, 8] = 3.0
        x_A[0, 0, 9] = -3.0

        x_B = torch.zeros(1, 1, d_model, dtype=torch.float32)
        x_B[0, 0, 2] = 4.0
        x_B[0, 0, 3] = -4.0
        x_B[0, 0, 16] = 4.0
        x_B[0, 0, 17] = -4.0
        x_B[0, 0, 8] = 3.0
        x_B[0, 0, 9] = -3.0

        u_A = torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) / (2.0**0.5)
        u_B = torch.tensor([0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]) / (2.0**0.5)

        valid = torch.ones(1, 1, dtype=torch.bool)
        _, mu, L, _, _, _ = cab(x_A, valid)
        _, mu, L, _, _, _ = cab(x_B, valid, mu_init=mu, L_init=L)
        b_scalar_before = float((u_B * mu[0, 0, 0]).sum().item())
        a_scalar_v1 = float((u_A * mu[0, 0, 0]).sum().item())

        for new_v in (1.5, -2.5):
            x_A_ow = x_A.clone()
            x_A_ow[0, 0, 8] = new_v
            x_A_ow[0, 0, 9] = -new_v
            _, mu, L, _, _, _ = cab(x_A_ow, valid, mu_init=mu, L_init=L)

        b_scalar_after = float((u_B * mu[0, 0, 0]).sum().item())
        a_scalar_after = float((u_A * mu[0, 0, 0]).sum().item())

    diff_B = abs(b_scalar_after - b_scalar_before)
    assert diff_B < 1e-5, f"Orthogonal entity B drifted by {diff_B} (> 1e-5)"
    assert abs(a_scalar_after - a_scalar_v1) > 1.0, "Entity A should reflect overwrite"


def test_sparse_top2_unrouted_booths_untouched_and_l_orth() -> None:
    enforce_strict_fp32_v141()
    torch.manual_seed(303)
    d_model = 64
    h_l1 = 2
    n_booths = 8
    cab = MahalanobisDeltaSPD8Cabinet(
        d_model=d_model,
        h_l1=h_l1,
        n_booths=n_booths,
        d_ff=256,
        ckpt_stride=64,
        spd_dim=8,
        seq_window=128,
        lambda_min=1e-3,
        lambda_orth=0.05,
    )
    cab.post_init_c1(lm_causal_shift=False)

    with torch.no_grad():
        cab.router_centroids.copy_(torch.randn_like(cab.router_centroids) * 0.5)
    opt = torch.optim.Adam([cab.router_centroids], lr=0.08)
    for _ in range(150):
        opt.zero_grad()
        l_orth, _ = cab.compute_router_orth_loss(lambda_orth=1.0)
        l_orth.backward()
        opt.step()
    _, off_cos = cab.compute_router_orth_loss(lambda_orth=0.05)
    assert float(off_cos.item()) <= 0.15, f"offdiag_router_cos={float(off_cos.item())} > 0.15"

    with torch.no_grad():
        cab.eval()
        x_single = torch.randn(1, 1, d_model, dtype=torch.float32)
        x_seq = x_single.expand(1, 6, d_model).contiguous()
        valid = torch.ones(1, 6, dtype=torch.bool)

        x_in = cab.ln1(x_seq)
        _, r_write, top2_idx = cab.route_top2(x_in)
        assert (r_write > 0.0).sum(dim=-1).max().item() <= 2

        mu0 = torch.randn(1, h_l1, n_booths, 8, dtype=torch.float32) * 0.1
        L0_mat = torch.eye(8, dtype=torch.float32).view(1, 1, 1, 8, 8).expand(1, h_l1, n_booths, 8, 8).clone()
        L0_packed = pack_tril_d(L0_mat, 8)
        _, mu_f, L_f, _, _, _ = cab(x_seq, valid, mu_init=mu0, L_init=L0_packed)

        for hi in range(h_l1):
            routed = set(int(i) for i in top2_idx[0, 0, hi].tolist())
            assert len(routed) == 2
            for bi in range(n_booths):
                if bi not in routed:
                    assert float((mu_f[0, hi, bi] - mu0[0, hi, bi]).abs().max().item()) == 0.0
                    assert float((L_f[0, hi, bi] - L0_packed[0, hi, bi]).abs().max().item()) == 0.0


def test_cli_smoke_gate_g_c1_receipt(out_dir: Path | None = None) -> None:
    if not DEFAULT_TOK_PATH.exists():
        raise AssertionError(f"Missing tokenizer at {DEFAULT_TOK_PATH}")
    if out_dir is None:
        with tempfile.TemporaryDirectory() as td:
            test_cli_smoke_gate_g_c1_receipt(Path(td))
            return

    rc = c1_main(
        [
            "--tier",
            "XS_250k",
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--steps",
            "8",
            "--smoke",
        ]
    )
    assert rc == 0
    receipt_path = out_dir / "gate_g_c1_receipt.json"
    assert receipt_path.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert receipt["gate"] == "G-C1"
    assert receipt["signed_by_model"] == SIGNED_BY_MODEL
    assert receipt["smoke"] is True

    sweep = receipt["multi_needle_overwrite_sweep"]
    ablation = receipt["ablation_uniform_decay_control"]
    assert set(sweep.keys()) == {"1000", "4000", "16000", "32000", "64000"}
    assert set(ablation.keys()) == {"1000", "32000", "64000"}
    for h_res in sweep.values():
        assert h_res["cholesky_faults"] == 0
        assert h_res["nan_faults"] == 0
    for h_res in ablation.values():
        assert h_res["cholesky_faults"] == 0
        assert h_res["nan_faults"] == 0

    audit = receipt["order_invariance_audit"]
    assert audit["mean_pairwise_jsd_nats"] <= 0.05
    assert audit["offdiag_router_cos"] <= 0.15

    expected_checks = {
        "recall_32k_ge_85",
        "recall_64k_ge_75",
        "stale_intrusion_le_5",
        "zero_cholesky_nan_faults",
        "ablation_outperformed",
        "order_jsd_le_0_05",
        "router_cos_le_0_15",
    }
    assert set(receipt["gate_checks"].keys()) == expected_checks
    assert receipt["gate_checks"]["zero_cholesky_nan_faults"] is True
    assert receipt["gate_checks"]["order_jsd_le_0_05"] is True
    assert receipt["gate_checks"]["router_cos_le_0_15"] is True
    assert receipt["gate_passed"] == all(receipt["gate_checks"].values())


class TestV141Pillar3(unittest.TestCase):
    def test_1_ast_zero_crutch_scan(self) -> None:
        test_ast_zero_crutch_v141_zero_violations()

    def test_2_pd_cholesky_1000_adversarial_downdates(self) -> None:
        test_pd_cholesky_1000_adversarial_downdates()

    def test_3_orthogonal_fact_preservation(self) -> None:
        test_orthogonal_fact_preservation_under_overwrite()

    def test_4_sparse_top2_and_l_orth(self) -> None:
        test_sparse_top2_unrouted_booths_untouched_and_l_orth()

    def test_5_cli_smoke_gate_g_c1_receipt(self) -> None:
        test_cli_smoke_gate_g_c1_receipt()


if __name__ == "__main__":
    unittest.main(verbosity=2)
