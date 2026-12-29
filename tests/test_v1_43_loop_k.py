"""CPU unit tests for IMM v1.43 Loop K Roofline Kernel Evolution (Gen-K0 .. Gen-K3).

Covers:
  1. validate_preflight_math_v143 for Gen-K1, Gen-K2, Gen-K3 (CTA occupancy, HBM/FLOPs, VRAM <= 9800, stability).
  2. verify_structural_ast_diff passes for K0->K1, K0->K2, K0->K3 and rejects synthetic scalar-only tweaks.
  3. Zero runtime scalar `if` statements inside @triton.jit kernels (strict tl.where discipline).
  4. Gen-K1 forward/backward parity vs dense reference + exact 0.0 dormant booth invariance on CPU.
  5. Gen-K2 fused RMSNorm+QKV + K1 forward/backward parity on CPU.
  6. Gen-K3 FusedTritonSwiGLU forward/backward parity on CPU.
  7. IMMPureLM_v1_43 multi-generation forward+backward + promotion gate + --smoke CLI ledger generation on CPU.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from imm_v1_40_zero_crutch import EOS_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.triton_kernels_1_40 import fused_chunk_l0_wy_delta, pack_tril8, unpack_tril8
from imm_v1_42_overnight.track_n2_roofline_kernels import (
    _estimate_tier_param_counts,
    fused_rmsnorm_linear_split,
    sparse_top2_lazy_clock_k2_dense_ref,
)
from imm_v1_43_h780m import H780M_MAX_TOTAL_PARAMS, H780M_MAX_VRAM_MIB, H780M_MIN_TOTAL_PARAMS
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    scan_python_file_v143,
    validate_preflight_math_v143,
    verify_structural_ast_diff,
)
from imm_v1_43_h780m.loop_k_kernel_evolution import (
    FusedTritonSwiGLU,
    GenK2FusedRMSNormQKV,
    H780M_CONFIG,
    IMMPureLM_v1_43,
    SIGNED_BY_MODEL,
    SMOKE_TEST_CONFIG,
    StandardSwiGLUFFN,
    build_preflight_math_gen_k,
    genk1_high_occupancy_sparse_top2_k2,
    genk2_bf16_tc_l0_wy_delta,
    verify_generation_ast_diff,
)


class TestV143LoopK(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(143)

    def test_h780m_param_band_and_alignment(self) -> None:
        pc = _estimate_tier_param_counts(H780M_CONFIG, VOCAB_SIZE_V140)
        self.assertGreaterEqual(pc["total"], H780M_MIN_TOTAL_PARAMS)
        self.assertLessEqual(pc["total"], H780M_MAX_TOTAL_PARAMS)
        self.assertEqual(H780M_CONFIG["d_model"] % 128, 0)
        self.assertEqual(H780M_CONFIG["d_ff"] % 128, 0)

    def test_preflight_math_v143_all_generations(self) -> None:
        for gen in ("K1", "K2", "K3"):
            pf = build_preflight_math_gen_k(gen)
            val = validate_preflight_math_v143(pf)
            self.assertTrue(val["valid"], f"Gen-{gen} preflight errors: {val['errors']}")
            self.assertEqual(pf["roofline"]["cta_count"], 256)
            self.assertEqual(pf["roofline"]["rtx_5070_sms"], 48)
            self.assertEqual(pf["roofline"]["rtx_3060_sms"], 28)
            self.assertLessEqual(pf["vram_budget_mib"]["total_vram_mib"], H780M_MAX_VRAM_MIB)
            self.assertLessEqual(pf["stability_bounds"]["jacobian_spectral_norm_max"], 1.0)
            self.assertAlmostEqual(pf["stability_bounds"]["pd_cholesky_floor"], 1e-4)
            self.assertEqual(pf["signed_by_model"], SIGNED_BY_MODEL)
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                for rkey in ("hbm_bytes_per_token", "flops_per_token", "arithmetic_intensity_flops_per_byte", "cta_count"):
                    bad_pf = copy.deepcopy(pf)
                    bad_pf["roofline"][rkey] = bad_val
                    self.assertFalse(validate_preflight_math_v143(bad_pf)["valid"])
                bad_vram = copy.deepcopy(pf)
                bad_vram["vram_budget_mib"]["total_vram_mib"] = bad_val
                self.assertFalse(validate_preflight_math_v143(bad_vram)["valid"])
                for skey in ("jacobian_spectral_norm_max", "pd_cholesky_floor"):
                    bad_stab = copy.deepcopy(pf)
                    bad_stab["stability_bounds"][skey] = bad_val
                    self.assertFalse(validate_preflight_math_v143(bad_stab)["valid"])

    def test_structural_ast_diff_passes_and_rejects_scalar_only(self) -> None:
        for gen in ("K1", "K2", "K3"):
            res = verify_generation_ast_diff(gen, "K0")
            self.assertTrue(res["structural_change_detected"], f"Gen-{gen} failed AST-Diff")
            self.assertFalse(res["scalar_only_rejected"], f"Gen-{gen} flagged scalar-only")
            self.assertTrue(res["passed"])

        base_fn = (
            "def candidate_kernel(x, lr=0.002, lam=1e-4):\n"
            "    y = x * 0.5 + lam\n"
            "    return y * lr\n"
        )
        scalar_only_fn = (
            "def candidate_kernel(x, lr=0.0025, lam=2e-4):\n"
            "    y = x * 0.75 + lam\n"
            "    return y * lr\n"
        )
        rej = verify_structural_ast_diff(base_fn, scalar_only_fn)
        self.assertFalse(rej["structural_change_detected"])
        self.assertTrue(rej["scalar_only_rejected"])
        self.assertFalse(rej["passed"])

        alpha_base = "def f(x):\n    lr = 0.001\n    return x * lr\n"
        alpha_cand = (
            "def f(y):\n"
            '    """cosmetic doc"""\n'
            "    _dummy = 1\n"
            "    pass\n"
            "    alpha = 0.005\n"
            "    return y * alpha\n"
        )
        rej_alpha = verify_structural_ast_diff(alpha_base, alpha_cand)
        self.assertFalse(rej_alpha["passed"])
        self.assertTrue(rej_alpha["scalar_only_rejected"])

        async_base = "async def g(x, cond):\n    if cond:\n        return x * 0.1\n    return x\n"
        async_cand = (
            "async def g(z, flag):\n"
            '    """async doc"""\n'
            "    if True and (False or flag):\n"
            "        return z * 0.9\n"
            "    return z\n"
        )
        rej_async = verify_structural_ast_diff(async_base, async_cand)
        self.assertFalse(rej_async["passed"])
        self.assertTrue(rej_async["scalar_only_rejected"])

    def test_triton_kernels_have_zero_runtime_scalar_if(self) -> None:
        src_path = PYTHON_DIR / "imm_v1_43_h780m" / "loop_k_kernel_evolution.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        allowed_constexpr_ifs = {"APPLY_SOFTPLUS", "EMIT_INPUT_GRADS", "HAS_VALID", "HAS_BIAS", "has_reset"}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                is_triton_jit = any(
                    (isinstance(d, ast.Attribute) and d.attr == "jit")
                    or (isinstance(d, ast.Name) and d.id == "jit")
                    for d in node.decorator_list
                )
                if not is_triton_jit:
                    continue
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If):
                        test_names = {n.id for n in ast.walk(sub.test) if isinstance(n, ast.Name)}
                        self.assertTrue(
                            test_names.issubset(allowed_constexpr_ifs),
                            f"Runtime scalar `if` in @triton.jit {node.name} line {sub.lineno}: {test_names}",
                        )

    def test_gen_k1_fwd_bwd_parity_and_dormant_zero_drift(self) -> None:
        b, t_len, h_l1, n_booths = 2, 48, 3, 8
        v_obs = F.normalize(torch.randn(b, t_len, h_l1, 8), dim=-1)
        route_logits = torch.randn(b, t_len, h_l1, n_booths)
        # Dormant booths 6 & 7
        route_logits[..., 6:] = -1e4
        z_erase = torch.randn(b, t_len, h_l1) - 1.0
        p_bias = torch.randn(b, t_len, h_l1, n_booths) * 0.1
        valid_tok = torch.ones(b, t_len, dtype=torch.bool)
        valid_tok[1, -5:] = False
        mu_init = torch.randn(b, h_l1, n_booths, 8) * 0.1
        L_init = torch.zeros(b, h_l1, n_booths, 36)
        L_init[..., :8] = 0.54132485

        v_c = v_obs.clone().requires_grad_(True)
        z_c = z_erase.clone().requires_grad_(True)
        pb_c = p_bias.clone().requires_grad_(True)
        mu_c = mu_init.clone().requires_grad_(True)
        L_c = L_init.clone().requires_grad_(True)

        ro_k1, dl_k1, mh_k1, mu_k1, L_k1 = genk1_high_occupancy_sparse_top2_k2(
            v_c, route_logits, z_c, pb_c, valid_tok, mu_c, L_c,
            apply_softplus_init=True, lambda_min=1e-4, subblock_size=12,
        )

        v_r = v_obs.clone().requires_grad_(True)
        z_r = z_erase.clone().requires_grad_(True)
        pb_r = p_bias.clone().requires_grad_(True)
        mu_r = mu_init.clone().requires_grad_(True)
        L_r = L_init.clone().requires_grad_(True)

        ro_ref, dl_ref, mh_ref, mu_ref, L_ref = sparse_top2_lazy_clock_k2_dense_ref(
            v_r, route_logits, z_r, pb_r, valid_tok, mu_r, L_r,
            apply_softplus_init=True, lambda_min=1e-4,
        )

        self.assertLessEqual(float(torch.amax((ro_k1 - ro_ref).abs()).item()), 1e-4)
        self.assertLessEqual(float(torch.amax((dl_k1 - dl_ref).abs()).item()), 1e-4)
        self.assertLessEqual(float(torch.amax((mh_k1 - mh_ref).abs()).item()), 1e-4)
        self.assertLessEqual(float(torch.amax((mu_k1 - mu_ref).abs()).item()), 1e-4)
        self.assertLessEqual(float(torch.amax((L_k1 - L_ref).abs()).item()), 1e-4)

        w_ro = torch.randn_like(ro_ref)
        w_dl = torch.randn_like(dl_ref)
        w_mh = torch.randn_like(mh_ref)
        w_mu = torch.randn_like(mu_ref)
        w_L = torch.randn_like(L_ref)
        loss_k1 = (ro_k1 * w_ro).sum() + (dl_k1 * w_dl).sum() + (mh_k1 * w_mh).sum() + (mu_k1 * w_mu).sum() + (L_k1 * w_L).sum()
        loss_ref = (ro_ref * w_ro).sum() + (dl_ref * w_dl).sum() + (mh_ref * w_mh).sum() + (mu_ref * w_mu).sum() + (L_ref * w_L).sum()
        g_k1 = torch.autograd.grad(loss_k1, (v_c, z_c, pb_c, mu_c, L_c))
        g_ref = torch.autograd.grad(loss_ref, (v_r, z_r, pb_r, mu_r, L_r))
        for ga, gb in zip(g_k1, g_ref):
            self.assertLessEqual(float(torch.amax((ga - gb).abs()).item()), 1e-4)

        with torch.no_grad():
            L0_packed = pack_tril8(unpack_tril8(L_init, apply_softplus_diag=True))
            self.assertEqual(float(torch.amax((mu_k1[:, :, 6:, :] - mu_init[:, :, 6:, :]).abs()).item()), 0.0)
            self.assertEqual(float(torch.amax((L_k1[:, :, 6:, :] - L0_packed[:, :, 6:, :]).abs()).item()), 0.0)

    def test_gen_k2_fused_rmsnorm_qkv_and_k1_parity(self) -> None:
        b, t_len, d_model = 2, 32, 128
        splits = (64, 64, 64, 64)
        total_out = sum(splits)
        x = torch.randn(b, t_len, d_model)
        rms_w = torch.ones(d_model) + 0.1 * torch.randn(d_model)
        w_proj = torch.randn(total_out, d_model) * 0.05
        bias = torch.randn(total_out) * 0.01
        valid_tok = torch.ones(b, t_len, dtype=torch.bool)
        valid_tok[1, -4:] = False

        mega = GenK2FusedRMSNormQKV(d_model, splits, bias=True)
        with torch.no_grad():
            mega.rms_weight.copy_(rms_w)
            mega.w_qkv_gate.copy_(w_proj)
            assert mega.bias is not None
            mega.bias.copy_(bias)

        x_c = x.clone().requires_grad_(True)
        out_c = torch.cat(mega(x_c, valid_mask=valid_tok, use_bf16=False), dim=-1)

        x_r = x.clone().requires_grad_(True)
        rms_r = rms_w.clone().requires_grad_(True)
        wp_r = w_proj.clone().requires_grad_(True)
        b_r = bias.clone().requires_grad_(True)
        _, views_r = fused_rmsnorm_linear_split(
            x_r, rms_r, wp_r, splits, bias=b_r, valid_mask=valid_tok, eps=1e-6, use_bf16=False
        )
        out_r = torch.cat(views_r, dim=-1)
        self.assertLessEqual(float(torch.amax((out_c - out_r).abs()).item()), 1e-5)

        w_out = torch.randn_like(out_c)
        g_c = torch.autograd.grad((out_c * w_out).sum(), (x_c, mega.rms_weight, mega.w_qkv_gate, mega.bias))
        g_r = torch.autograd.grad((out_r * w_out).sum(), (x_r, rms_r, wp_r, b_r))
        for ga, gb in zip(g_c, g_r):
            self.assertLessEqual(float(torch.amax((ga - gb).abs()).item()), 1e-4)

        # K1 parity check
        hr, hd, d_head = 2, 2, 32
        qr = F.normalize(torch.randn(b, t_len, hr, d_head), dim=-1)
        kr = F.normalize(torch.randn(b, t_len, hr, d_head), dim=-1)
        vr = torch.randn(b, t_len, hr, d_head) * 0.5
        gr = torch.randn(b, t_len, hr)
        bro = torch.randn(b, t_len, hr)
        qd = F.normalize(torch.randn(b, t_len, hd, d_head), dim=-1)
        kd = F.normalize(torch.randn(b, t_len, hd, d_head), dim=-1)
        vd = torch.randn(b, t_len, hd, d_head) * 0.5
        ad = torch.randn(b, t_len, hd)
        bd = torch.randn(b, t_len, hd)
        th = torch.linspace(0.01, 0.2, d_head // 2).unsqueeze(0).expand(hr, -1).contiguous()
        sr0 = torch.zeros(b, hr, d_head, d_head)
        sd0 = torch.zeros(b, hd, d_head, d_head)

        yr1, yd1, sr1, sd1 = fused_chunk_l0_wy_delta(
            qr, kr, vr, gr, bro, qd, kd, vd, ad, bd, th, valid_tok, sr0, sd0, bf16=False, debug_fp32=True
        )
        yr2, yd2, sr2, sd2 = genk2_bf16_tc_l0_wy_delta(
            qr, kr, vr, gr, bro, qd, kd, vd, ad, bd, th, valid_tok, sr0, sd0, bf16=False, debug_fp32=True
        )
        self.assertLessEqual(float(torch.amax((yr1 - yr2).abs()).item()), 1e-5)
        self.assertLessEqual(float(torch.amax((yd1 - yd2).abs()).item()), 1e-5)
        self.assertLessEqual(float(torch.amax((sr1 - sr2).abs()).item()), 1e-5)
        self.assertLessEqual(float(torch.amax((sd1 - sd2).abs()).item()), 1e-5)

    def test_gen_k3_fused_swiglu_fwd_bwd_parity(self) -> None:
        b, t_len, d_model, d_ff = 2, 40, 128, 256
        h_mid = torch.randn(b, t_len, d_model) * 0.5
        v_f = torch.ones(b, t_len, 1)
        v_f[1, -3:, :] = 0.0

        fused = FusedTritonSwiGLU(d_model, d_ff, t_tile=16)
        ref = StandardSwiGLUFFN(d_model, d_ff)
        with torch.no_grad():
            ref.rms_weight.copy_(fused.rms_weight)
            ref.w_gate.copy_(fused.w_gate)
            ref.w_up.copy_(fused.w_up)
            ref.w_down.copy_(fused.w_down)

        hc = h_mid.clone().requires_grad_(True)
        hr = h_mid.clone().requires_grad_(True)
        out_c = fused(hc, v_f, use_bf16=False)
        out_r = ref(hr, v_f, use_bf16=False)
        self.assertLessEqual(float(torch.amax((out_c - out_r).abs()).item()), 1e-5)

        w_out = torch.randn_like(out_c)
        gc = torch.autograd.grad((out_c * w_out).sum(), (hc, fused.rms_weight, fused.w_gate, fused.w_up, fused.w_down))
        gr = torch.autograd.grad((out_r * w_out).sum(), (hr, ref.rms_weight, ref.w_gate, ref.w_up, ref.w_down))
        for ga, gb in zip(gc, gr):
            self.assertLessEqual(float(torch.amax((ga - gb).abs()).item()), 1e-4)

    def test_model_forward_backward_smoke_all_gens(self) -> None:
        x = torch.randint(12, 256, (2, 32), dtype=torch.long)
        y = torch.roll(x, shifts=-1, dims=1)
        y[:, -1] = EOS_ID
        for gen in ("K0", "K1", "K2", "K3"):
            model = IMMPureLM_v1_43(cfg=SMOKE_TEST_CONFIG, generation=gen, vocab_size=512, chunk_size=16, t_tile_ce=16)
            out = model.forward_lm(x, targets=y, grad_ckpt_every=1, bf16_gemm=False)
            loss = out["total_loss"]
            self.assertTrue(bool(torch.isfinite(loss).all()))
            loss.backward()
            self.assertGreater(model.o1_state_bytes(batch_size=2), 0)

    def test_smoke_cli_ledger_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                sys.executable,
                str(PYTHON_DIR / "imm_v1_43_h780m" / "loop_k_kernel_evolution.py"),
                "--smoke",
                "--campaign-dir",
                tmpdir,
                "--no-public-mirror",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            rep = json.loads(proc.stdout)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["signed_by_model"], SIGNED_BY_MODEL)
            ledger_path = Path(tmpdir) / "kernel_evolution_ledger.json"
            self.assertTrue(ledger_path.is_file())
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(ledger["signed_by_model"], SIGNED_BY_MODEL)
            for gen in ("K1", "K2", "K3"):
                self.assertTrue(ledger["generations"][gen]["parity_ok"])
                self.assertTrue(ledger["generations"][gen]["ast_diff_passed"])
                self.assertTrue(ledger["generations"][gen]["preflight_valid"])
                self.assertEqual(rep["parity"][gen]["bf16_tol"], 1.5e-3)
                self.assertEqual(rep["parity"][gen]["fp32_tol"], 1e-4)
                self.assertFalse(rep["parity"][gen]["use_bf16_tol"])
                self.assertTrue((Path(tmpdir) / f"preflight_math_gen_{gen.lower()}.json").is_file())

    def test_ast_zero_crutch_clean(self) -> None:
        v1 = scan_python_file_v143(PYTHON_DIR / "imm_v1_43_h780m" / "loop_k_kernel_evolution.py")
        v2 = scan_python_file_v143(Path(__file__).resolve())
        self.assertEqual(v1, [])
        self.assertEqual(v2, [])


if __name__ == "__main__":
    unittest.main()
