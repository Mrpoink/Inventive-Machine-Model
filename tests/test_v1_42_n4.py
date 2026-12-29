"""CPU unit & smoke tests for IMM v1.42 Track N4 (Rayleigh CL & WSD Dress Rehearsal)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_40_zero_crutch import PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import build_v140_model
from imm_v1_42_overnight.ast_zero_crutch_v142 import (
    scan_python_file_v142,
    validate_preflight_math,
)
from imm_v1_42_overnight.track_n4_rayleigh_wsd import (
    ContiguousUniqueSliceStreamer,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOK_PATH,
    FusedChunkedLinearCE,
    RAYLEIGH_EPS,
    RayleighFisherTrustRegion,
    SmoothSVDProjector,
    build_preflight_math_n4,
    run_track_n4,
    sparse_top2_spd8_l1_k2,
    sparse_top2_write_gate,
    verify_train_val_disjoint,
    write_preflight_math_n4,
    wsd_schedule_multiplier,
)

N4_MODULE_PATH = PYTHON_ROOT / "imm_v1_42_overnight" / "track_n4_rayleigh_wsd.py"


def test_ast_zero_crutch_n4_and_tests() -> None:
    for target in (N4_MODULE_PATH, Path(__file__).resolve()):
        violations = scan_python_file_v142(target)
        assert violations == [], f"AST violations in {target.name}: {violations}"

    # Verify zero tensor scaffold calls in track_n4_rayleigh_wsd.py
    tree = ast.parse(N4_MODULE_PATH.read_text(encoding="utf-8"))
    forbidden_attrs = {"clamp", "clamp_", "masked_fill", "masked_fill_", "logdet", "slogdet"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Forbidden scaffold attr {node.attr}"


def test_preflight_math_n4_validation() -> None:
    payload = build_preflight_math_n4()
    chk = validate_preflight_math(payload)
    assert chk["valid"] is True, f"preflight errors: {chk['errors']}"
    assert payload["track_id"] == "N4"
    assert payload["signed_by_model"] == "Gemini 4 Flash"
    c50 = payload["closed_form_derivations"]["c_single_pass_50m_dress_rehearsal_budget"]
    assert c50["epochs_le_1_0"] is True
    assert c50["epochs_consumed"] <= 1.0
    assert payload["closed_form_derivations"]["b_closed_form_rayleigh_fisher_trust_region"]["eps"] == RAYLEIGH_EPS

    with tempfile.TemporaryDirectory() as td:
        out_p = write_preflight_math_n4(Path(td))
        assert out_p.exists()
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert validate_preflight_math(loaded)["valid"] is True


def test_svd_smooth_projection_eigenvalues_and_attenuation() -> None:
    torch.manual_seed(14201)
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    cal_batches = torch.randint(12, VOCAB_SIZE_V140, (2, 17), dtype=torch.long)

    proj = SmoothSVDProjector(block_size=768, gamma_mode="median")
    stats = proj.calibrate(model, cal_batches, batch_size=2)
    assert stats["calibrated_layers"] > 0

    # Check spectral attenuation eigenvalues: 0 < gamma/(sigma+gamma) = 1 - sigma/(sigma+gamma) <= 1
    for factors in proj.svd_factors.values():
        for u_l, sigma_l, gamma_l in factors:
            assert gamma_l > 0.0
            eig_p = float(gamma_l) / (sigma_l + float(gamma_l))
            eig_sub = 1.0 - sigma_l / (sigma_l + float(gamma_l))
            assert torch.allclose(eig_p, eig_sub, atol=1e-6)
            assert bool(torch.all(eig_p > 0.0).item())
            assert bool(torch.all(eig_p <= 1.0 + 1e-6).item())
            pos = sigma_l > 1e-6
            if bool(pos.any().item()):
                assert bool(torch.all(eig_p[pos] < 1.0).item())

    # Verify exact orthogonal attenuation on a rank-1 gradient aligned vs orthogonal to top singular vec
    u_ff, s_ff, g_ff = proj.svd_factors["layers.0.ff1.weight"][0]
    top_idx = int(torch.argmax(s_ff).item())
    bot_idx = int(torch.argmin(s_ff).item())
    u_top = u_ff[:, top_idx : top_idx + 1]
    u_bot = u_ff[:, bot_idx : bot_idx + 1]

    g_aligned = torch.ones((model.layers[0].ff1.weight.shape[0], 1)) @ u_top.T
    g_orth = torch.ones((model.layers[0].ff1.weight.shape[0], 1)) @ u_bot.T
    p_aligned = SmoothSVDProjector.project_matrix_with_svd(g_aligned, u_ff, s_ff, g_ff)
    p_orth = SmoothSVDProjector.project_matrix_with_svd(g_orth, u_ff, s_ff, g_ff)

    expected_top_scale = float(g_ff / (s_ff[top_idx] + g_ff))
    expected_bot_scale = float(g_ff / (s_ff[bot_idx] + g_ff))
    assert abs(float(p_aligned.norm() / g_aligned.norm()) - expected_top_scale) < 1e-4
    assert abs(float(p_orth.norm() / g_orth.norm()) - expected_bot_scale) < 1e-4
    assert float(p_aligned.norm() / g_aligned.norm()) < float(p_orth.norm() / g_orth.norm())


def test_rayleigh_trust_region_closed_form_bound() -> None:
    torch.manual_seed(14202)
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    cal_batches = torch.randint(12, VOCAB_SIZE_V140, (2, 17), dtype=torch.long)

    rt = RayleighFisherTrustRegion(eps=RAYLEIGH_EPS)
    init_info = rt.initialize(model, cal_batches, batch_size=2)
    assert init_info["analytic_runs"] == 1
    budget = rt.eps * rt.l_pre

    # Perturb model weights far outside the trust region
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "birth" not in name and p.requires_grad:
                p.add_(0.25)

    before = rt.measure_quadratic_drift(model)
    assert before["quad_kl_drift"] > budget

    proj = rt.project_trust_region(model)
    assert proj["scale_s"] < 1.0
    assert proj["quad_after"] <= budget + 1e-6

    after = rt.measure_quadratic_drift(model)
    assert after["quad_kl_drift"] <= budget + 1e-6

    # Verify sequential Task A Fisher accumulation updates F_cum
    task_batches = torch.randint(12, VOCAB_SIZE_V140, (2, 17), dtype=torch.long)
    prev_sum = sum(float(v.sum().item()) for v in rt.f_cum.values())
    rt.accumulate_task(model, task_batches, batch_size=2, task_weight=2.0)
    new_sum = sum(float(v.sum().item()) for v in rt.f_cum.values())
    assert new_sum > prev_sum


def test_train_val_disjointness_and_nonrepeating_slice() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        train_p = td_p / "train.bin"
        val_p = td_p / "val.bin"
        same_copy = td_p / "train_dup.bin"

        arr_tr = np.arange(100, 100 + 200, dtype=np.uint16)
        arr_va = np.arange(1000, 1000 + 200, dtype=np.uint16)
        arr_tr.tofile(train_p)
        arr_va.tofile(val_p)
        arr_tr.tofile(same_copy)

        info = verify_train_val_disjoint(train_p, val_p)
        assert info["disjoint"] is True

        # Must reject identical path or identical header SHA-256
        for bad_pair in ((train_p, train_p), (train_p, same_copy)):
            raised = False
            try:
                verify_train_val_disjoint(*bad_pair)
            except ValueError:
                raised = True
            assert raised is True

        streamer = ContiguousUniqueSliceStreamer(
            train_p,
            val_p,
            slice_start=0,
            slice_end=128,
            seq_len=15,
            batch_size=2,
        )
        seen_tokens: list[int] = []
        for _ in range(4):
            xb = streamer.next_batch(torch.device("cpu"))
            assert xb.shape == (2, 16)
            seen_tokens.extend(int(x) for x in xb[:, :-1].reshape(-1).tolist())
        assert streamer.repeated_blocks == 0
        assert streamer.epochs_consumed <= 1.0
        assert len(seen_tokens) == len(set(seen_tokens))

        exhausted = False
        try:
            streamer.next_batch(torch.device("cpu"))
        except StopIteration:
            exhausted = True
        assert exhausted is True


def test_n1_sparse_top2_exact_identity_and_n2_chunked_ce() -> None:
    torch.manual_seed(14203)
    # N1 Sparse Top-2 exact identity on dormant booths
    w_raw = torch.randn(2, 6, 3, 8)
    rho = torch.full((2, 6, 3), 0.85)
    r_sparse, gamma_b = sparse_top2_write_gate(w_raw, rho)
    assert bool(torch.all((r_sparse > 0.0).sum(dim=-1) == 2).item())
    dormant = r_sparse == 0.0
    assert bool(torch.all(gamma_b[dormant] == 1.0).item())

    # Full forward + backward through sparse_top2_spd8_l1_k2
    v_raw = torch.randn(2, 6, 3, 8, requires_grad=True)
    v_obs = F.normalize(v_raw, dim=-1)
    r_dense = torch.softmax(w_raw, dim=-1).detach().requires_grad_(True)
    p_bias = torch.zeros(2, 6, 3, 8, requires_grad=True)
    rho_req = torch.full((2, 6, 3), 0.85, requires_grad=True)
    valid = torch.ones((2, 6), dtype=torch.bool)
    mu0 = torch.zeros(2, 3, 8, 8, requires_grad=True)
    L0 = torch.zeros(2, 3, 8, 36)
    L0[..., :8] = 0.54132485
    L0.requires_grad_(True)

    ro, dl, mh, mu_f, L_f = sparse_top2_spd8_l1_k2(
        v_obs, r_dense, p_bias, rho_req, valid, mu0, L0, apply_softplus_init=True
    )
    loss_n1 = ro.pow(2).mean() + dl.pow(2).mean() + mh.pow(2).mean()
    loss_n1.backward()
    assert torch.isfinite(mu_f).all() and torch.isfinite(L_f).all()
    assert v_raw.grad is not None and torch.isfinite(v_raw.grad).all()

    # N2 FusedChunkedLinearCE forward + backward parity with F.cross_entropy
    h1 = torch.randn(2, 9, 16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w1 = torch.randn(32, 16, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    e1 = torch.randn(4, 16, requires_grad=True)
    e2 = e1.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, 36, (2, 9))
    tgt[0, 0] = PAD_ID

    ce_mod = FusedChunkedLinearCE(t_tile=4)
    loss_n2 = ce_mod(h1, w1, tgt, ext_emb=e1, lm_scale=0.5)
    w_all = torch.cat([w2, e2], dim=0)
    lg_ref = F.linear(h2, w_all) * 0.5
    mask_ref = (tgt != PAD_ID).reshape(-1)
    loss_ref = F.cross_entropy(lg_ref.reshape(-1, 36)[mask_ref], tgt.reshape(-1)[mask_ref])
    assert abs(float(loss_n2.item()) - float(loss_ref.item())) < 1e-5
    loss_n2.backward()
    loss_ref.backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)
    assert torch.allclose(e1.grad, e2.grad, atol=1e-5)

    # WSD schedule 5% / 80% / 15%
    assert abs(wsd_schedule_multiplier(0, 100) - 0.2) < 1e-6
    assert abs(wsd_schedule_multiplier(4, 100) - 1.0) < 1e-6
    assert abs(wsd_schedule_multiplier(50, 100) - 1.0) < 1e-6
    assert abs(wsd_schedule_multiplier(99, 100, min_lr_ratio=0.10) - 0.10) < 1e-6


def test_smoke_cpu_part_4a_and_part_4b() -> None:
    if not DEFAULT_TOK_PATH.exists():
        return
    with tempfile.TemporaryDirectory() as td:
        rep = run_track_n4(
            mode="all",
            tier="XS_250k",
            init_ckpt=None,
            stage_e_corpus_dir=DEFAULT_STAGE_E_CORPUS_DIR,
            tok_path=DEFAULT_TOK_PATH,
            out_dir=Path(td),
            device_str="cpu",
            steps_per_task=1,
            seed=14201,
            smoke=True,
        )
        assert rep["signed_by_model"] == "Gemini 4 Flash"
        assert rep["preflight_valid"] is True
        p4a = rep["part_4a"]
        assert p4a is not None
        assert p4a["replay_pct"] == 0.0
        assert p4a["analytic_runs"] == 1
        assert set(p4a["arms"].keys()) == {"rayleigh_svd_aligned", "permuted_falsification"}

        p4b = rep["part_4b"]
        assert p4b is not None
        assert len(p4b["val_bpb_checkpoints"]) == 5
        assert p4b["epochs_le_1_0"] is True
        assert p4b["repeated_blocks"] == 0
        assert p4b["loss_spike_count"] == 0
        assert p4b["nan_or_cholesky_faults"] == 0
        assert (Path(td) / "preflight_math_n4.json").exists()
        assert (Path(td) / "track_n4_report.json").exists()
        assert (Path(td) / "ckpt_dress_rehearsal_final.pt").exists()


def main() -> None:
    t0 = time.perf_counter()
    tests = [
        test_ast_zero_crutch_n4_and_tests,
        test_preflight_math_n4_validation,
        test_svd_smooth_projection_eigenvalues_and_attenuation,
        test_rayleigh_trust_region_closed_form_bound,
        test_train_val_disjointness_and_nonrepeating_slice,
        test_n1_sparse_top2_exact_identity_and_n2_chunked_ce,
        test_smoke_cpu_part_4a_and_part_4b,
    ]
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(f"ALL {len(tests)} N4 TESTS PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
