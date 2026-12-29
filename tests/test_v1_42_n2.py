"""Strict CPU unit & parity tests for IMM v1.42 Track N2 (< 35s)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import torch
import torch.nn.functional as F

from imm_v1_42_overnight.ast_zero_crutch_v142 import (
    scan_python_file_v142,
    validate_preflight_math,
)
from imm_v1_42_overnight.track_n2_roofline_kernels import (
    FusedChunkedLinearCE,
    FusedLayerInputMegakernel,
    IMMPureLM_v1_42,
    SIGNED_BY_MODEL,
    SelectiveCompiledSwiGLU,
    V142_SCALE_TIERS,
    build_preflight_math_n2,
    fused_chunked_linear_ce,
    sparse_top2_lazy_clock_k2,
    sparse_top2_lazy_clock_k2_dense_ref,
    weighted_grad_reduce,
    write_preflight_math_n2,
)

TRACK_N2_PATH = PYTHON_DIR / "imm_v1_42_overnight" / "track_n2_roofline_kernels.py"


def test_preflight_math_and_ast() -> None:
    pf = build_preflight_math_n2()
    res = validate_preflight_math(pf)
    assert res["valid"], f"preflight invalid: {res['errors']}"
    assert pf["signed_by_model"] == SIGNED_BY_MODEL

    rl = pf["roofline"]
    ce_info = rl["fused_chunked_ce"]
    assert ce_info["t_tile"] == 512
    assert ce_info["full_fp32_logits_fwd_bytes"] == 4 * 2048 * 16384 * 4
    assert ce_info["tiled_fp32_logits_bytes"] == 512 * 16384 * 4
    assert ce_info["logit_buffer_reduction_fwd_x"] == 16.0

    k2_info = rl["sparse_top2_lazy_clock_k2"]
    assert k2_info["hbm_reduction_16_booth_x"] == 8.0
    assert k2_info["hbm_reduction_64_booth_x"] == 32.0

    k6_scales = rl["k6_pcie_allreduce_4_scales"]["scales"]
    for tier in ("H_150M", "M_250M", "M_325M", "M_500M"):
        assert tier in k6_scales
        assert 0.0 < k6_scales[tier]["pcie_overhead_pct_bf16"] < 15.0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path, pf_written = write_preflight_math_n2(Path(tmpdir))
        assert out_path.is_file()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert validate_preflight_math(loaded)["valid"]
        assert pf_written["track_id"] == "N2"

    ast_violations = scan_python_file_v142(TRACK_N2_PATH)
    assert ast_violations == [], f"AST violations: {ast_violations}"


def test_fused_chunked_linear_ce_parity() -> None:
    g = torch.Generator(device="cpu").manual_seed(142)
    b, t_len, d_model, v_base, k_ext = 2, 600, 64, 300, 48
    lm_scale = 8.0 / (float(d_model) ** 0.5)

    h = torch.randn((b, t_len, d_model), generator=g, dtype=torch.float32) * 0.5
    w_base = torch.randn((v_base, d_model), generator=g, dtype=torch.float32) * 0.1
    w_ext = torch.randn((k_ext, d_model), generator=g, dtype=torch.float32) * 0.1
    targets = torch.randint(0, v_base + k_ext, (b, t_len), generator=g, dtype=torch.long)
    targets[:, ::17] = -100  # ignore_index=-100 coverage

    # Reference FP32
    h_ref = h.clone().requires_grad_(True)
    wb_ref = w_base.clone().requires_grad_(True)
    we_ref = w_ext.clone().requires_grad_(True)
    w_all = torch.cat([wb_ref, we_ref], dim=0)
    logits_ref = F.linear(h_ref.reshape(-1, d_model), w_all) * lm_scale
    loss_ref = F.cross_entropy(logits_ref, targets.reshape(-1), ignore_index=-100)
    loss_ref.backward()

    # FP32 FusedChunkedLinearCE (exercising T_tile=512 over N=1200 rows)
    h_f32 = h.clone().requires_grad_(True)
    wb_f32 = w_base.clone().requires_grad_(True)
    we_f32 = w_ext.clone().requires_grad_(True)
    ce_mod = FusedChunkedLinearCE(lm_scale=lm_scale, ignore_index=-100, t_tile=512, v_tile=128)
    loss_f32 = ce_mod(h_f32, wb_f32, targets, w_ext=we_f32, use_bf16=False)
    loss_f32.backward()

    assert (loss_f32 - loss_ref).abs().item() <= 1e-5
    assert (h_f32.grad - h_ref.grad).abs().max().item() <= 1e-5
    assert (wb_f32.grad - wb_ref.grad).abs().max().item() <= 1e-5
    assert (we_f32.grad - we_ref.grad).abs().max().item() <= 1e-5

    # BF16 GEMM + FP32 Online LSE parity <= 1.5e-3
    h_bf = h.clone().requires_grad_(True)
    wb_bf = w_base.clone().requires_grad_(True)
    we_bf = w_ext.clone().requires_grad_(True)
    loss_bf = fused_chunked_linear_ce(
        h_bf,
        wb_bf,
        targets,
        w_ext=we_bf,
        lm_scale=lm_scale,
        ignore_index=-100,
        t_tile=512,
        v_tile=128,
        use_bf16=True,
    )
    loss_bf.backward()
    assert (loss_bf - loss_ref).abs().item() <= 1.5e-3
    assert (h_bf.grad - h_ref.grad).abs().max().item() <= 1.5e-3
    assert (wb_bf.grad - wb_ref.grad).abs().max().item() <= 1.5e-3
    assert (we_bf.grad - we_ref.grad).abs().max().item() <= 1.5e-3

    # All-ignored edge case
    all_ign = torch.full_like(targets, -100)
    h_z = h.clone().requires_grad_(True)
    wb_z = w_base.clone().requires_grad_(True)
    loss_z = ce_mod(h_z, wb_z, all_ign)
    loss_z.backward()
    assert loss_z.item() == 0.0
    assert h_z.grad.abs().max().item() == 0.0
    assert wb_z.grad.abs().max().item() == 0.0


def test_sparse_top2_lazy_clock_k2_parity_and_dormant_invariance() -> None:
    g = torch.Generator(device="cpu").manual_seed(2026)
    b, t_len, h_l1, n_booths, d_b = 2, 6, 2, 16, 8
    lambda_min = 1e-4

    v_obs = F.normalize(torch.randn((b, t_len, h_l1, d_b), generator=g, dtype=torch.float32), p=2, dim=-1)
    # Deterministic distinct routing logits so only a subset of booths are ever touched
    route_logits = torch.full((b, t_len, h_l1, n_booths), -10.0, dtype=torch.float32)
    route_logits[..., 1] = 2.0
    route_logits[..., 4] = 1.5
    route_logits[..., 9] = 0.5
    route_logits = route_logits + 0.05 * torch.randn(route_logits.shape, generator=g)

    z_erase = torch.randn((b, t_len, h_l1), generator=g, dtype=torch.float32)
    p_bias = torch.randn((b, t_len, h_l1, n_booths), generator=g, dtype=torch.float32) * 0.2
    valid_tok = torch.ones((b, t_len), dtype=torch.bool)
    valid_tok[1, -1] = False

    mu_0 = torch.randn((b, h_l1, n_booths, d_b), generator=g, dtype=torch.float32) * 0.1
    L_0 = torch.zeros((b, h_l1, n_booths, 36), dtype=torch.float32)
    L_0[..., :d_b] = 0.54132485

    # Sparse Top-2
    v_sp = v_obs.clone().requires_grad_(True)
    r_sp = route_logits.clone().requires_grad_(True)
    z_sp = z_erase.clone().requires_grad_(True)
    p_sp = p_bias.clone().requires_grad_(True)
    mu_sp = mu_0.clone().requires_grad_(True)
    L_sp = L_0.clone().requires_grad_(True)
    ro_sp, dl_sp, mh_sp, muf_sp, Lf_sp = sparse_top2_lazy_clock_k2(
        v_sp, r_sp, z_sp, p_sp, valid_tok, mu_sp, L_sp, apply_softplus_init=True, lambda_min=lambda_min
    )
    loss_sp = ro_sp.pow(2).sum() + dl_sp.sum() + 0.5 * mh_sp.sum() + muf_sp.pow(2).sum() + Lf_sp.pow(2).sum()
    loss_sp.backward()

    # Exact dense reference
    v_rf = v_obs.clone().requires_grad_(True)
    r_rf = route_logits.clone().requires_grad_(True)
    z_rf = z_erase.clone().requires_grad_(True)
    p_rf = p_bias.clone().requires_grad_(True)
    mu_rf = mu_0.clone().requires_grad_(True)
    L_rf = L_0.clone().requires_grad_(True)
    ro_rf, dl_rf, mh_rf, muf_rf, Lf_rf = sparse_top2_lazy_clock_k2_dense_ref(
        v_rf, r_rf, z_rf, p_rf, valid_tok, mu_rf, L_rf, apply_softplus_init=True, lambda_min=lambda_min
    )
    loss_rf = ro_rf.pow(2).sum() + dl_rf.sum() + 0.5 * mh_rf.sum() + muf_rf.pow(2).sum() + Lf_rf.pow(2).sum()
    loss_rf.backward()

    assert (ro_sp - ro_rf).abs().max().item() <= 1e-5
    assert (dl_sp - dl_rf).abs().max().item() <= 1e-5
    assert (mh_sp - mh_rf).abs().max().item() <= 1e-5
    assert (muf_sp - muf_rf).abs().max().item() <= 1e-5
    assert (Lf_sp - Lf_rf).abs().max().item() <= 1e-5

    assert (v_sp.grad - v_rf.grad).abs().max().item() <= 1e-5
    assert (r_sp.grad - r_rf.grad).abs().max().item() <= 1e-5
    assert (z_sp.grad - z_rf.grad).abs().max().item() <= 1e-5
    assert (p_sp.grad - p_rf.grad).abs().max().item() <= 1e-5
    assert (mu_sp.grad - mu_rf.grad).abs().max().item() <= 1e-5
    assert (L_sp.grad - L_rf.grad).abs().max().item() <= 1e-5

    # Verify exact 0.0 dormant booth drift (booths 0, 2, 3, 5..8, 10..15 were never top-2)
    top2_all = torch.topk(route_logits, k=2, dim=-1).indices
    touched = set(int(x) for x in top2_all.reshape(-1).tolist())
    dormant = [n for n in range(n_booths) if n not in touched]
    assert len(dormant) >= 10
    dorm_t = torch.tensor(dormant, dtype=torch.long)
    assert (muf_sp[:, :, dorm_t] - mu_0[:, :, dorm_t]).abs().max().item() == 0.0
    # Unpacked init L_0 diag is softplus(0.54132485)+1e-5 ~ 1.00001
    L0_expected_diag = F.softplus(L_0[:, :, dorm_t, :d_b]) + 1e-5
    assert (Lf_sp[:, :, dorm_t, :d_b] - L0_expected_diag).abs().max().item() <= 1e-6
    assert Lf_sp[:, :, dorm_t, d_b:].abs().max().item() == 0.0

    # Verify BF16 inputs forward + backward parity <= 1.5e-3 vs dense reference on BF16 inputs
    v_bf = v_obs.bfloat16().clone().requires_grad_(True)
    r_bf = route_logits.bfloat16().clone().requires_grad_(True)
    z_bf = z_erase.bfloat16().clone().requires_grad_(True)
    p_bf = p_bias.bfloat16().clone().requires_grad_(True)
    mu_bf = mu_0.clone().requires_grad_(True)
    L_bf = L_0.clone().requires_grad_(True)
    ro_bf, dl_bf, mh_bf, muf_bf, Lf_bf = sparse_top2_lazy_clock_k2(
        v_bf, r_bf, z_bf, p_bf, valid_tok, mu_bf, L_bf, apply_softplus_init=True, lambda_min=lambda_min
    )
    (ro_bf.pow(2).sum() + dl_bf.sum() + 0.5 * mh_bf.sum() + muf_bf.pow(2).sum() + Lf_bf.pow(2).sum()).backward()

    v_rf_bf = v_obs.bfloat16().clone().requires_grad_(True)
    r_rf_bf = route_logits.bfloat16().clone().requires_grad_(True)
    z_rf_bf = z_erase.bfloat16().clone().requires_grad_(True)
    p_rf_bf = p_bias.bfloat16().clone().requires_grad_(True)
    mu_rf_bf = mu_0.clone().requires_grad_(True)
    L_rf_bf = L_0.clone().requires_grad_(True)
    ro_rf_bf, dl_rf_bf, mh_rf_bf, muf_rf_bf, Lf_rf_bf = sparse_top2_lazy_clock_k2_dense_ref(
        v_rf_bf, r_rf_bf, z_rf_bf, p_rf_bf, valid_tok, mu_rf_bf, L_rf_bf, apply_softplus_init=True, lambda_min=lambda_min
    )
    (
        ro_rf_bf.pow(2).sum() + dl_rf_bf.sum() + 0.5 * mh_rf_bf.sum() + muf_rf_bf.pow(2).sum() + Lf_rf_bf.pow(2).sum()
    ).backward()

    assert (ro_bf - ro_rf_bf).abs().max().item() <= 1.5e-3
    assert (dl_bf - dl_rf_bf).abs().max().item() <= 1.5e-3
    assert (mh_bf - mh_rf_bf).abs().max().item() <= 1.5e-3
    assert (v_bf.grad - v_rf_bf.grad).float().abs().max().item() <= 1.5e-3
    assert (r_bf.grad - r_rf_bf.grad).float().abs().max().item() <= 1.5e-3
    assert (z_bf.grad - z_rf_bf.grad).float().abs().max().item() <= 1.5e-3
    assert (p_bf.grad - p_rf_bf.grad).float().abs().max().item() <= 1.5e-3


def test_fused_layer_input_megakernel_and_swiglu() -> None:
    g = torch.Generator(device="cpu").manual_seed(77)
    b, t_len, d_model = 2, 16, 64
    l0_dim, l1_dim = 48, 32
    x = torch.randn((b, t_len, d_model), generator=g, dtype=torch.float32)
    valid = torch.ones((b, t_len), dtype=torch.bool)
    valid[0, -1] = False

    mega = FusedLayerInputMegakernel(d_model, (l0_dim, l1_dim), bias=True)
    with torch.no_grad():
        mega.rms_weight.copy_(torch.randn((d_model,), generator=g) * 0.2 + 1.0)
        mega.bias.copy_(torch.randn((l0_dim + l1_dim,), generator=g) * 0.1)

    # Separate reference RMSNorm + separate L0/L1 linear projections
    w_l0 = mega.w_fused_in[:l0_dim].detach().clone().requires_grad_(True)
    w_l1 = mega.w_fused_in[l0_dim:].detach().clone().requires_grad_(True)
    b_l0 = mega.bias[:l0_dim].detach().clone().requires_grad_(True)
    b_l1 = mega.bias[l0_dim:].detach().clone().requires_grad_(True)
    rms_w_ref = mega.rms_weight.detach().clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)

    v_f = valid.unsqueeze(-1).to(dtype=torch.float32)
    x_masked = x_ref * v_f
    x_norm_ref = x_masked * torch.rsqrt(x_masked.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rms_w_ref * v_f
    y_l0_ref = F.linear(x_norm_ref, w_l0, b_l0)
    y_l1_ref = F.linear(x_norm_ref, w_l1, b_l1)
    loss_ref = y_l0_ref.pow(2).sum() + (y_l1_ref * 0.7).pow(2).sum()
    loss_ref.backward()

    x_mg = x.clone().requires_grad_(True)
    _, (y_l0_mg, y_l1_mg) = mega(x_mg, valid_mask=valid, use_bf16=False)
    loss_mg = y_l0_mg.pow(2).sum() + (y_l1_mg * 0.7).pow(2).sum()
    loss_mg.backward()

    assert (y_l0_mg - y_l0_ref).abs().max().item() <= 1e-5
    assert (y_l1_mg - y_l1_ref).abs().max().item() <= 1e-5
    assert (x_mg.grad - x_ref.grad).abs().max().item() <= 1e-5
    assert (mega.rms_weight.grad - rms_w_ref.grad).abs().max().item() <= 1e-5
    w_grad_ref = torch.cat([w_l0.grad, w_l1.grad], dim=0)
    b_grad_ref = torch.cat([b_l0.grad, b_l1.grad], dim=0)
    assert (mega.w_fused_in.grad - w_grad_ref).abs().max().item() <= 1e-5
    assert (mega.bias.grad - b_grad_ref).abs().max().item() <= 1e-5

    # SelectiveCompiledSwiGLU clean eager fallback on CPU
    swiglu = SelectiveCompiledSwiGLU(d_model=d_model, d_ff=128)
    ok_compile = swiglu.compile_if_cuda(enable=True, device_type="cpu")
    assert not ok_compile
    h_out = swiglu(x_mg.detach(), v_f, use_bf16=False)
    assert h_out.shape == x.shape and torch.isfinite(h_out).all()


def test_weighted_65_35_gradient_reduction_and_h150m_o1_bytes() -> None:
    g = torch.Generator(device="cpu").manual_seed(99)
    b_total, b0, b1 = 20, 13, 7  # exact 65:35 split
    k_accum = 6
    d_in, d_out = 32, 16

    lin_full = torch.nn.Linear(d_in, d_out, bias=True)
    lin_0 = torch.nn.Linear(d_in, d_out, bias=True)
    lin_1 = torch.nn.Linear(d_in, d_out, bias=True)
    lin_0.load_state_dict(lin_full.state_dict())
    lin_1.load_state_dict(lin_full.state_dict())

    xs = [torch.randn((b_total, d_in), generator=g, dtype=torch.float32) for _ in range(k_accum)]
    ys = [torch.randn((b_total, d_out), generator=g, dtype=torch.float32) for _ in range(k_accum)]

    # Full batch K=6 accum
    lin_full.zero_grad()
    for k in range(k_accum):
        loss_f = (lin_full(xs[k]) - ys[k]).pow(2).mean() / float(k_accum)
        loss_f.backward()

    # Split 65:35 (13 vs 7) K=6 accum + weighted_grad_reduce
    lin_0.zero_grad()
    lin_1.zero_grad()
    for k in range(k_accum):
        l0 = (lin_0(xs[k][:b0]) - ys[k][:b0]).pow(2).mean() / float(k_accum)
        l1 = (lin_1(xs[k][b0:]) - ys[k][b0:]).pow(2).mean() / float(k_accum)
        l0.backward()
        l1.backward()

    g_sync = weighted_grad_reduce(
        [p.grad for p in lin_0.parameters()],
        [p.grad for p in lin_1.parameters()],
        weight_0=float(b0 * k_accum),
        weight_1=float(b1 * k_accum),
    )
    for g_s, p_f in zip(g_sync, lin_full.parameters()):
        assert (g_s - p_f.grad).abs().max().item() <= 1e-5

    # Verify IMMPureLM_v1_42 scale tier configs & O(1) state bytes
    assert set(V142_SCALE_TIERS.keys()) == {"H_150M", "M_250M", "M_325M", "M_500M"}
    m = IMMPureLM_v1_42(tier_name="H_150M", vocab_size=256, compile_swiglu=True)
    assert not m._swiglu_compiled
    assert m.o1_state_bytes(batch_size=1) > 2_000_000
    x_lm = torch.randint(12, 256, (1, 16), generator=g, dtype=torch.long)
    y_lm = torch.randint(12, 256, (1, 16), generator=g, dtype=torch.long)
    out = m.forward_lm(x_lm, targets=y_lm, bf16_gemm=False)
    out["total_loss"].backward()
    assert torch.isfinite(out["total_loss"]).all()


def main() -> int:
    t0 = time.perf_counter()
    test_preflight_math_and_ast()
    test_fused_chunked_linear_ce_parity()
    test_sparse_top2_lazy_clock_k2_parity_and_dormant_invariance()
    test_fused_layer_input_megakernel_and_swiglu()
    test_weighted_65_35_gradient_reduction_and_h150m_o1_bytes()
    elapsed = time.perf_counter() - t0
    print(f"test_v1_42_n2: ALL 5 TESTS PASSED in {elapsed:.2f}s (signed_by={SIGNED_BY_MODEL})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
