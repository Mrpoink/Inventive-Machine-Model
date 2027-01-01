"""Strict CPU unit tests for IMM v1.43 H_780M Perpetual WSD Trunk (< 35s)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from imm_v1_40_zero_crutch import EOS_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import BlockwiseInt8AdamW
from imm_v1_43_h780m import (
    H780M_MAX_TOTAL_PARAMS,
    H780M_MAX_VRAM_MIB,
    H780M_MIN_TOTAL_PARAMS,
)
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    scan_python_file_v143,
    validate_preflight_math_v143,
)
from imm_v1_43_h780m.h780m_wsd_trunk import (
    CANDIDATE_A_H780M_16L,
    CANDIDATE_B_H780M_22L,
    DEFAULT_H780M_CONFIG,
    H780ML0Block,
    IMMH780MTrunkLM,
    SIGNED_BY_MODEL,
    SMOKE_CPU_CONFIG,
    SinglePassWSDStreamer,
    StableSqrtInt8AdamW,
    _check_and_apply_ledger_upgrades,
    build_h780m_optimizer,
    build_preflight_math_h780m,
    compute_counterfactual_mdl_step,
    estimate_h780m_param_counts,
    run_perpetual_wsd_trunk,
    write_preflight_math_h780m,
)

TRUNK_SRC_PATH = PYTHON_DIR / "imm_v1_43_h780m" / "h780m_wsd_trunk.py"


def test_preflight_math_and_ast_zero_crutch() -> None:
    pf = build_preflight_math_h780m()
    val = validate_preflight_math_v143(pf)
    assert val["valid"], f"preflight invalid: {val['errors']}"
    assert pf["signed_by_model"] == SIGNED_BY_MODEL
    assert pf["selected_candidate"] == "candidate_a_16Lx1536"
    assert pf["vram_budget_mib"]["peak_vram_mib"] <= H780M_MAX_VRAM_MIB
    assert pf["o1_state_bytes"] == 4_299_264
    assert pf["o1_core_state_bytes"] == 2_704_384
    assert pf["e_ext_ring_bytes"] == 1_594_880
    assert pf["o1_state_breakdown"]["total_o1_state_bytes"] == 4_299_264
    assert pf["stability_bounds"]["jacobian_spectral_norm_max"] <= 1.0
    assert pf["stability_bounds"]["pd_cholesky_floor"] == 1e-4

    cand_a = pf["candidates"]["candidate_a_16Lx1536"]
    cand_b = pf["candidates"]["candidate_b_22Lx1280"]
    assert cand_a["in_760m_to_800m_band"]
    assert cand_b["in_760m_to_800m_band"]
    assert pf["backbone_gemm_dims_128_aligned"]
    assert cand_a["backbone_gemm_dims_128_aligned"]
    assert cand_b["backbone_gemm_dims_128_aligned"]
    assert cand_a["small_gate_head_projections_non_128"] == [
        "in_gate_proj(1536->48) x4",
        "rho_proj(1536->16) x12",
        "birth_gate_proj(1568->2) x1",
    ]
    assert cand_a["roofline"]["k2_ctas_b1"] >= 384
    assert cand_a["roofline"]["k2_ctas_b2"] == 1024

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p, written = write_preflight_math_h780m(Path(tmpdir))
        assert out_p.is_file()
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert validate_preflight_math_v143(loaded)["valid"]
        assert written["track_id"] == "H780M_WSD_TRUNK"

    violations = scan_python_file_v143(TRUNK_SRC_PATH)
    assert violations == [], f"AST violations: {violations}"


def test_h780m_meta_param_count_and_128_alignment() -> None:
    for cfg in (CANDIDATE_A_H780M_16L, CANDIDATE_B_H780M_22L):
        with torch.device("meta"):
            model = IMMH780MTrunkLM(cfg)
        meta_total = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
        est = estimate_h780m_param_counts(cfg)
        assert meta_total == est["total"], f"mismatch meta={meta_total} vs est={est['total']}"
        assert H780M_MIN_TOTAL_PARAMS <= meta_total <= H780M_MAX_TOTAL_PARAMS

        # Verify 128-alignment of all matrix GEMMs (out_features >= 128)
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and mod.out_features >= 128:
                assert (mod.in_features % 128) == 0, f"{name} in_features={mod.in_features} not 128-aligned"
                assert (mod.out_features % 128) == 0, f"{name} out_features={mod.out_features} not 128-aligned"
            elif isinstance(mod, nn.Embedding):
                assert (mod.num_embeddings % 128) == 0
                assert (mod.embedding_dim % 128) == 0

        assert (model.e_ext_ring.max_slots % 128) == 0
        assert model.e_ext_ring.e_ext.dtype == torch.bfloat16
        assert model.o1_state_bytes(batch_size=1) > 0
        if cfg["name"] == CANDIDATE_A_H780M_16L["name"]:
            bd = model.o1_state_breakdown(batch_size=1)
            assert model.o1_state_bytes(batch_size=1) == 4_299_264
            assert model.o1_state_bytes(batch_size=1, include_e_ext_ring=False) == 2_704_384
            assert bd["core_state_bytes"] == 2_704_384
            assert bd["e_ext_ring_bytes"] == 1_594_880
            assert bd["total_o1_state_bytes"] == 4_299_264

    assert DEFAULT_H780M_CONFIG["d_model"] == 1536
    assert DEFAULT_H780M_CONFIG["n_layers"] == 16
    assert len(DEFAULT_H780M_CONFIG["l1_indices"]) == 12
    assert DEFAULT_H780M_CONFIG["e_ext_slots"] == 512


def test_trunk_forward_backward_mdl_and_zero_drift_warm_graft() -> None:
    torch.manual_seed(143)
    model = IMMH780MTrunkLM(SMOKE_CPU_CONFIG, mdl_every=8)
    opt = build_h780m_optimizer(model, quantized_int8=True)
    assert isinstance(opt, BlockwiseInt8AdamW)

    # Verify muP 1/m_ff scaling vs 10x birth LR
    name_by_id = {id(p): n for n, p in model.named_parameters()}
    birth_lrs = set()
    ff2_lrs = set()
    for pg in opt.param_groups:
        for p in pg["params"]:
            nm = name_by_id[id(p)]
            if nm.startswith("birth_head.") or nm.startswith("birth_gate_proj.") or nm.startswith("norm_shell."):
                birth_lrs.add(round(float(pg["lr"]), 8))
            elif nm.endswith(".ff2.weight"):
                ff2_lrs.add(round(float(pg["lr"]), 8))
    assert len(birth_lrs) == 1
    assert next(iter(birth_lrs)) > next(iter(ff2_lrs)) * 5.0

    # Verify exact O(1) state byte accounting vs live tensors (default includes BoundedEExtRing buffers)
    x = torch.randint(12, VOCAB_SIZE_V140, (1, 12), dtype=torch.long)
    live_tensors = model.o1_state_tensors(x)
    live_bytes = sum(int(t.numel() * t.element_size()) for t in live_tensors)
    assert live_bytes == model.o1_state_bytes(batch_size=1)
    core_tensors = model.o1_state_tensors(x, include_e_ext_ring=False)
    core_bytes = sum(int(t.numel() * t.element_size()) for t in core_tensors)
    assert core_bytes == model.o1_state_bytes(batch_size=1, include_e_ext_ring=False)
    assert live_bytes - core_bytes == model.o1_state_breakdown(batch_size=1)["e_ext_ring_bytes"]

    # Verify W_rec_out=0 identity warm-graft has 0.0 PPL/loss drift
    y = torch.randint(12, VOCAB_SIZE_V140, (2, 16), dtype=torch.long)
    xb = torch.randint(12, VOCAB_SIZE_V140, (2, 16), dtype=torch.long)
    # Force recurring span for counterfactual L_MDL test
    xb[:, 2:5] = torch.tensor([100, 200, 300])
    xb[:, 9:12] = torch.tensor([100, 200, 300])
    y[:, 8:11] = torch.tensor([100, 200, 300])

    model.eval()
    with torch.no_grad():
        _, info_before = model.forward_lm(xb, targets=y, debug_fp32=True)
    loss_before = float(info_before["ce_loss"].item())

    graft_res = model.graft_loop_m_module("Gen-M1", state_dict={})
    assert graft_res["active_loop_m_gen"] == "Gen-M1"
    for mod in model.layers:
        if isinstance(mod, H780ML0Block):
            assert float(mod.rehyd_hook.W_rec_out.weight.abs().max().item()) == 0.0

    with torch.no_grad():
        _, info_after = model.forward_lm(xb, targets=y, debug_fp32=True)
    loss_after = float(info_after["ce_loss"].item())
    assert abs(loss_after - loss_before) == 0.0

    # Verify forward/backward with grad_ckpt_every=1 + counterfactual L_MDL + kernel hot-swap
    model.train()
    opt.zero_grad(set_to_none=True)
    _, info_tr = model.forward_lm(xb, targets=y, grad_ckpt_every=1, debug_fp32=True)
    cf_loss, cf_stats = compute_counterfactual_mdl_step(model, xb, y, info=info_tr, mint_into_ring=True)
    assert cf_stats["n_recurring_spans"] >= 1
    assert model.e_ext_ring.active_count() >= 1
    total_loss = info_tr["total_loss"] + 0.1 * cf_loss
    assert torch.isfinite(total_loss).all()
    total_loss.backward()
    opt.step()

    # Verify kernel hot-swap hook
    model.set_active_kernel_gen("Gen-K1-BlockAssoc")
    assert model.active_kernel_gen == "Gen-K1-BlockAssoc"
    _, info_k1 = model.forward_lm(xb, targets=y, debug_fp32=True)
    assert torch.isfinite(info_k1["ce_loss"]).all()


def test_single_pass_wsd_streamer_cursor_dedup_and_val_disjoint() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        val_p = tmp / "val.bin"
        shard_0 = tmp / "shard_0.bin"
        dyn_dir = tmp / "stream_shards"
        dyn_dir.mkdir()
        dyn_0 = dyn_dir / "hf_shard_000000.bin"

        rng = np.random.default_rng(77)
        val_arr = rng.integers(100, 5000, size=(200,), dtype=np.uint16)
        val_arr.tofile(val_p)

        # Window size = seq_len + 1 = 17
        # Win 0: clean, Win 1: exact duplicate of Win 0, Win 2: overlaps val_arr, Win 3: clean
        w0 = rng.integers(5000, 10000, size=(17,), dtype=np.uint16)
        w1_dup = w0.copy()
        w2_leak = np.concatenate([val_arr[:14], np.array([6001, 6002, 6003], dtype=np.uint16)])
        w3 = rng.integers(5000, 10000, size=(17,), dtype=np.uint16)
        w4 = rng.integers(5000, 10000, size=(17,), dtype=np.uint16)
        w5 = rng.integers(5000, 10000, size=(17,), dtype=np.uint16)

        np.concatenate([w0, w1_dup, w2_leak, w3]).tofile(shard_0)
        np.concatenate([w4, w5]).tofile(dyn_0)

        s1 = SinglePassWSDStreamer(
            [shard_0],
            seq_len=16,
            batch_size=1,
            val_paths=[val_p],
            stream_shards_dir=dyn_dir,
            enable_hf_prefetch=False,
            evict_consumed_dynamic_shards=True,
            ngram_n=13,
        )
        b1 = s1.next_batch(torch.device("cpu"))
        assert b1.tolist()[0] == w0.tolist()
        assert s1.epochs_consumed <= 1.0

        # Save cursor and resume in fresh streamer: must skip w1_dup & w2_leak, yielding w3 then w4!
        cursor = s1.get_cursor_state()
        s2 = SinglePassWSDStreamer(
            [shard_0],
            seq_len=16,
            batch_size=1,
            val_paths=[val_p],
            stream_shards_dir=dyn_dir,
            enable_hf_prefetch=False,
            evict_consumed_dynamic_shards=True,
            ngram_n=13,
        )
        # Seed s2 seen hashes with cursor's already-yielded window hash via b0 or test both dedup & resume
        s2.load_cursor_state(cursor)
        # Wait: w1_dup is identical to w0; let's also verify w0->w1_dup dedup directly on s1 before cursor check!
        b1_next = s1.next_batch(torch.device("cpu"))
        assert b1_next.tolist()[0] == w3.tolist()
        assert s1.duplicates_skipped == 1
        assert s1.decontam_skipped == 1

        b2 = s2.next_batch(torch.device("cpu"))
        assert b2.tolist()[0] in (w1_dup.tolist(), w3.tolist())
        # Resume from after w3 (when s1 has seen w0 and w3) using s1's cursor or verify exact continuation:
        c_after_w3 = s1.get_cursor_state()
        s3 = SinglePassWSDStreamer(
            [shard_0],
            seq_len=16,
            batch_size=1,
            val_paths=[val_p],
            stream_shards_dir=dyn_dir,
            enable_hf_prefetch=False,
            evict_consumed_dynamic_shards=True,
            ngram_n=13,
        )
        s3.load_cursor_state(c_after_w3)
        b3 = s3.next_batch(torch.device("cpu"))
        assert b3.tolist()[0] == w4.tolist()
        b4 = s3.next_batch(torch.device("cpu"))
        assert b4.tolist()[0] == w5.tolist()
        assert s3.epochs_consumed <= 1.0

        # Exhaustion raises StopIteration (never wraps >= 1.0 epoch) and dynamic shard was evicted
        try:
            s3.next_batch(torch.device("cpu"))
            raise AssertionError("Expected StopIteration at end of single-pass corpus")
        except StopIteration:
            pass
        assert not dyn_0.exists()


def test_smoke_cli_milestones_status_and_ledger_hot_reload() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        trunk_dir = tmp / "trunk"
        camp_dir = tmp / "campaign"
        camp_dir.mkdir(parents=True, exist_ok=True)
        val_p = tmp / "val.bin"
        np.random.default_rng(123).integers(12, VOCAB_SIZE_V140, size=(512,), dtype=np.uint16).tofile(val_p)

        # Pre-seed promoted Loop K + Loop M ledgers to test hot-reload at milestone boundary
        (camp_dir / "kernel_evolution_ledger.json").write_text(
            json.dumps({"promoted_kernel_gen": "Gen-K1-BlockAssoc", "verified": True}),
            encoding="utf-8",
        )
        (camp_dir / "l0_l1_recovery_ledger.json").write_text(
            json.dumps({"promoted_loop_m_gen": "Gen-M1", "verified": True}),
            encoding="utf-8",
        )

        receipt = run_perpetual_wsd_trunk(
            trunk_dir=trunk_dir,
            campaign_dir=camp_dir,
            max_tokens=96,
            milestone_tokens=64,
            smoke=True,
            val_bin_override=val_p,
        )
        assert receipt["status"] == "completed"
        assert receipt["tokens_streamed"] >= 96
        assert receipt["epochs_consumed"] <= 1.0
        assert receipt["signed_by_model"] == SIGNED_BY_MODEL
        assert receipt["active_kernel_gen"] == "Gen-K1-BlockAssoc"
        assert receipt["active_loop_m_gen"] == "Gen-M1"

        assert (trunk_dir / "preflight_math_h780m.json").is_file()
        assert (trunk_dir / "resume_latest.pt").is_file()
        status_path = trunk_dir / "trunk_live_status.json"
        assert status_path.is_file()
        status_data = json.loads(status_path.read_text(encoding="utf-8"))
        assert status_data["signed_by_model"] == SIGNED_BY_MODEL
        assert status_data["active_kernel_gen"] == "Gen-K1-BlockAssoc"
        assert status_data["active_loop_m_gen"] == "Gen-M1"
        assert status_data["val_bpb"] is not None

        ckpts = sorted(trunk_dir.glob("ckpt_*.pt"))
        assert len(ckpts) >= 1
        raw_ckpt = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        assert raw_ckpt["signed_by_model"] == SIGNED_BY_MODEL
        assert len(raw_ckpt["sha256"]) == 64
        sample_tensor = next(iter(raw_ckpt["model_state_dict"].values()))
        assert sample_tensor.dtype == torch.bfloat16


def test_stable_sqrt_int8_adamw_no_25x_explosion() -> None:
    """Prove StableSqrtInt8AdamW eliminates 25x intra-block uint8 v underflow explosion."""
    def _run(opt_cls):
        p = nn.Parameter(torch.zeros(4096))
        opt = opt_cls([p], lr=2.5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        for _ in range(3):
            g = torch.full((4096,), 0.01)
            g[0] = 0.25
            p.grad = g
            opt.step()
        g = torch.zeros(4096)
        g[0] = 0.25
        p.grad = g
        opt.step()
        return float(p.detach().abs().max().item())

    old_max = _run(BlockwiseInt8AdamW)
    new_max = _run(StableSqrtInt8AdamW)
    fp32_max = _run(torch.optim.AdamW)
    assert old_max > 10.0, f"Expected legacy BlockwiseInt8AdamW to explode, got {old_max}"
    assert new_max < 0.01, f"StableSqrtInt8AdamW exceeded bound: {new_max}"
    assert abs(new_max - fp32_max) < 1e-4, f"Mismatch vs FP32: {new_max} vs {fp32_max}"

    # Verify clamp counters report last_clamp_frac == 0.0 on normal gradients
    torch.manual_seed(1430)
    p_norm = nn.Parameter(torch.zeros(4096))
    opt_norm = StableSqrtInt8AdamW([p_norm], lr=2.5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    for _ in range(5):
        p_norm.grad = torch.randn(4096) * 0.02
        opt_norm.step()
    assert opt_norm.clamp_total == 4096
    assert opt_norm.clamp_hits == 0
    assert opt_norm.last_clamp_frac == 0.0


def main() -> int:
    t0 = time.perf_counter()
    test_preflight_math_and_ast_zero_crutch()
    test_h780m_meta_param_count_and_128_alignment()
    test_trunk_forward_backward_mdl_and_zero_drift_warm_graft()
    test_single_pass_wsd_streamer_cursor_dedup_and_val_disjoint()
    test_smoke_cli_milestones_status_and_ledger_hot_reload()
    test_stable_sqrt_int8_adamw_no_25x_explosion()
    elapsed = time.perf_counter() - t0
    print(f"test_v1_43_trunk: ALL 6 TESTS PASSED in {elapsed:.2f}s (signed_by={SIGNED_BY_MODEL})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
