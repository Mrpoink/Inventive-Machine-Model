"""CPU-only verification suite for IMM v1.41 Pillar II (Track B1 & Track B2)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import json
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec
from imm_v1_40_zero_crutch import BOS_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import build_v140_model
from imm_v1_41_inhouse import E_EXT_RING_MAX_BYTES_H150M, E_EXT_RING_MAX_SLOTS
from imm_v1_41_inhouse.ast_zero_crutch_v141 import scan_directory, scan_python_file
from imm_v1_41_inhouse.track_b1_mdl_birth import (
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOK_PATH,
    NormShellBirthHead,
    SessionMintController,
    attach_norm_shell_v141,
    build_b1_optimizer,
    compute_mdl_compression_loss,
    compute_mean_wte_l2,
    inspect_b1_head_lrs,
    run_gate_b1,
)
from imm_v1_41_inhouse.track_b2_eext_ring import (
    BoundedEExtRing,
    run_adversarial_crowding_soak,
    run_gate_b2,
    run_horizon_multiplier_benchmark,
)


def _approx_eq(val: float, target: float, rel: float = 1e-6) -> bool:
    return abs(float(val) - float(target)) <= rel * max(1.0, abs(float(target)))


def test_1_ast_zero_crutch_pillar2_zero_violations() -> None:
    inhouse_dir = PYTHON_ROOT / "imm_v1_41_inhouse"
    res = scan_directory(inhouse_dir)
    assert res["passed"] is True, f"AST violations in imm_v1_41_inhouse: {res['violations']}"
    assert res["violations_count"] == 0

    for fname in ("track_b1_mdl_birth.py", "track_b2_eext_ring.py"):
        v = scan_python_file(inhouse_dir / fname)
        assert v == [], f"Unexpected AST violations in {fname}: {v}"

    v_test = scan_python_file(Path(__file__).resolve())
    assert v_test == [], f"Unexpected AST violations in test file: {v_test}"


def test_2_norm_shell_birth_head_init_matches_wte_l2() -> None:
    torch.manual_seed(141)
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    expected_l2 = compute_mean_wte_l2(model.emb.weight)

    standalone = NormShellBirthHead(
        d_model=model.d_model,
        h_l1=model.h_l1,
        r_birth=model.r_birth,
        spd_dim=model.spd_dim,
        wte=model.emb.weight,
    )
    ro = torch.randn(2, 5, model.h_l1, 2 * model.spd_dim)
    h_pool = torch.randn(2, 5, model.d_model)
    out = standalone(ro, h_pool)
    out_l2 = float(out.norm(dim=-1).mean().item())
    assert abs(out_l2 - expected_l2) / expected_l2 < 1e-3
    assert abs(float(standalone.norm_shell.scalar_gain.item()) - expected_l2) < 1e-4

    shell = attach_norm_shell_v141(model)
    assert abs(float(shell.scalar_gain.item()) - expected_l2) < 1e-4
    hooked_out = model.birth_head(ro, h_pool)
    hooked_l2 = float(hooked_out.norm(dim=-1).mean().item())
    assert abs(hooked_l2 - expected_l2) / expected_l2 < 1e-3


def test_3_mdl_compression_loss_gradients_flow_to_gates_and_head() -> None:
    torch.manual_seed(141)
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    attach_norm_shell_v141(model)
    model.train()

    seq = [BOS_ID, 25, 401, 777, 30, 31, 32, 33, 401, 777, 34, 35]
    xb = torch.tensor([seq[:-1]], dtype=torch.long)
    yb = torch.tensor([seq[1:]], dtype=torch.long)

    model.zero_grad(set_to_none=True)
    loss, metrics = compute_mdl_compression_loss(
        model,
        xb,
        yb,
        top_k_births=2,
        lambda_mdl=1e-3,
        debug_fp32=True,
    )
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0
    assert metrics["n_recurring_spans"] >= 1
    assert metrics["total_loss"] >= 0.0

    loss.backward()
    gate_w_grad = model.birth_gate_proj.weight.grad
    gate_b_grad = model.birth_gate_proj.bias.grad
    assert gate_w_grad is not None and gate_b_grad is not None
    assert float(gate_w_grad[0].abs().sum().item()) > 0.0
    assert float(gate_w_grad[1].abs().sum().item()) > 0.0
    assert float(gate_b_grad[0].abs().item()) > 0.0
    assert float(gate_b_grad[1].abs().item()) > 0.0

    assert model.birth_head.w_down.weight.grad is not None
    assert float(model.birth_head.w_down.weight.grad.abs().sum().item()) > 0.0
    assert model.norm_shell.rms_weight.grad is not None
    assert float(model.norm_shell.rms_weight.grad.abs().sum().item()) > 0.0
    assert model.norm_shell.scalar_gain.grad is not None
    assert float(model.norm_shell.scalar_gain.grad.abs().item()) > 0.0


def test_4_width_invariant_10x_lr_across_tiers_including_h150m() -> None:
    lr_base = 0.0028
    expected_10x = 10.0 * lr_base
    for tier in ("XS_250k", "XL_10M", "H_150M"):
        model = build_v140_model(tier, device="cpu", vocab_size=VOCAB_SIZE_V140)
        attach_norm_shell_v141(model)
        opt = build_b1_optimizer(model, lr_base=lr_base)
        lrs = inspect_b1_head_lrs(opt, model)
        assert len(lrs["birth_gate_proj"]) == 1 and _approx_eq(lrs["birth_gate_proj"][0], expected_10x), f"{tier}: {lrs}"
        assert len(lrs["birth_head"]) == 1 and _approx_eq(lrs["birth_head"][0], expected_10x), f"{tier}: {lrs}"
        assert len(lrs["norm_shell"]) == 1 and _approx_eq(lrs["norm_shell"][0], expected_10x), f"{tier}: {lrs}"


def test_5_write_only_readout_and_zero_self_mint_bleed() -> None:
    torch.manual_seed(141)
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    attach_norm_shell_v141(model)
    model.eval()

    h_ln = torch.randn(2, 6, model.d_model)
    ext_emb = torch.randn(4, model.d_model)
    lg_low = model.compute_logits(h_ln, ext_emb=ext_emb, g_birth_ext=torch.full((4,), 0.01))
    lg_high = model.compute_logits(h_ln, ext_emb=ext_emb, g_birth_ext=torch.full((4,), 0.99))
    assert float((lg_low - lg_high).abs().max().item()) == 0.0

    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)
    ctrl = SessionMintController(model, codec, device=torch.device("cpu"))
    ctrl.ingest_user_turn("Hello assistant.", allow_mint=True)
    slots_before = ctrl.ring.active_count()
    gen_res = ctrl.generate_assistant_turn(max_new_tokens=6, temperature=0.0)
    assert gen_res["self_mint_events"] == 0
    assert ctrl.self_mint_events == 0
    assert ctrl.ring.active_count() == slots_before


def test_6_track_b1_smoke_receipt(tmp_path: Path | None = None) -> None:
    import math

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) if tmp_path is None else Path(tmp_path)
        receipt = run_gate_b1(
            tier="XS_250k",
            init_ckpt=None,
            stage_e_corpus_dir=DEFAULT_STAGE_E_CORPUS_DIR,
            tok_path=DEFAULT_TOK_PATH,
            out_dir=out_dir,
            device_str="cpu",
            steps=4,
            seed=101,
            smoke=True,
        )
        out_file = out_dir / "gate_g_b1_receipt.json"
        assert out_file.exists()
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        assert loaded["signed_by_model"] == "Gemini 4 Flash"
        assert loaded["schema"] == "imm_v1_41_gate_g_b1_receipt_v1"
        assert loaded["live_distractor_chat"]["self_mint_bleed_total"] == 0
        assert "v1_emission" in loaded and "v3_ungated" in loaded
        assert receipt["training"]["steps"] == 4
        assert loaded["training"]["initial_loss"] >= 0.0
        assert loaded["training"]["final_loss"] >= 0.0
        assert loaded["training"]["min_loss"] >= 0.0
        base_ppl = float(loaded["v3_ungated"]["base_ppl"])
        assert math.isfinite(base_ppl) and base_ppl < 1e5, f"base_ppl exploded: {base_ppl}"


def test_7_bounded_eext_ring_byte_cap_at_d768_and_telemetry() -> None:
    ring = BoundedEExtRing(max_slots=E_EXT_RING_MAX_SLOTS, d_model=768, device="cpu")
    assert ring.e_ext.shape == (256, 768)
    assert ring.e_ext.dtype == torch.bfloat16
    assert ring.u.dtype == torch.float32
    assert ring.ring_bytes() <= E_EXT_RING_MAX_BYTES_H150M
    assert ring.ring_mib() <= 0.40

    telem = ring.telemetry()
    assert telem["max_slots"] == 256
    assert telem["active_slots"] == 0
    assert telem["ring_mib"] <= 0.40
    assert set(telem["utility_quantiles"].keys()) == {"p0", "p25", "p50", "p75", "p95", "p100"}


def test_8_bounded_eext_ring_argmin_eviction_and_atomic_scrub() -> None:
    ring = BoundedEExtRing(max_slots=4, d_model=16, init_gamma_u=0.99, device="cpu")
    embs = [torch.full((16,), float(i + 1)) for i in range(5)]
    seqs = [[100 + i, 200 + i] for i in range(5)]

    for i in range(4):
        slot, evicted = ring.mint_or_refresh(embs[i], seqs[i], g_birth_val=1.0, label=f"sym_{i}")
        assert slot == i
        assert evicted is False

    boost_emit = torch.tensor([2.0, 2.0, 0.0, 2.0], dtype=torch.float32)
    ring.step_update(p_emit=boost_emit)
    assert int(torch.argmin(ring.u).item()) == 2

    slot5, evicted5 = ring.mint_or_refresh(embs[4], seqs[4], g_birth_val=1.5, label="sym_4")
    assert evicted5 is True
    assert slot5 == 2
    assert ring.evictions_total == 1
    assert ring.lookup_slot(seqs[2]) is None
    assert ring.lookup_slot(seqs[4]) == 2
    assert _approx_eq(float(ring.u[2].item()), 1.5, rel=1e-5)
    assert tuple(int(v) for v in ring.slot_token_seqs[2, :2].tolist()) == tuple(seqs[4])
    assert torch.allclose(ring.e_ext[2].float(), embs[4], atol=0.1)


def test_9_crowding_soak_50k_tokens_and_horizon_multiplier(tmp_path: Path | None = None) -> None:
    model = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    model.eval()
    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)

    soak = run_adversarial_crowding_soak(
        model,
        codec,
        max_slots=256,
        soak_tokens=50000,
        n_noise=1000,
        n_recurring=64,
        min_mentions=4,
        seed=101,
        device=torch.device("cpu"),
        smoke=False,
    )
    assert soak["max_ring_mib"] <= 0.40
    assert soak["recurring_survival_pct"] >= 90.0
    assert soak["one_off_uuid_residency_pct"] <= 10.0
    assert soak["telemetry"]["evictions_total"] > 0
    assert soak["passed"] is True

    horizon = run_horizon_multiplier_benchmark(
        model,
        codec,
        contexts=(2048, 4096, 8192),
        seed=101,
        device=torch.device("cpu"),
        smoke=True,
    )
    assert horizon["generation_step_reduction_pct"] >= 15.0
    assert horizon["effective_horizon_gain_pct"] >= 20.0
    assert horizon["passed"] is True
    ctx_keys = list(horizon["by_context"].keys())
    assert len(ctx_keys) == 2
    c0, c1 = horizon["by_context"][ctx_keys[0]], horizon["by_context"][ctx_keys[1]]
    assert c0["probe_tokens_bpe"] != c1["probe_tokens_bpe"]
    assert c0["probe_tokens_v1"] != c1["probe_tokens_v1"]
    assert c0["bpe_logit_norm"] != c1["bpe_logit_norm"]

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) if tmp_path is None else Path(tmp_path)
        b2_receipt = run_gate_b2(
            tier="XS_250k",
            ckpt=None,
            tok_path=DEFAULT_TOK_PATH,
            out_dir=out_dir,
            device_str="cpu",
            soak_tokens=50000,
            seed=101,
            smoke=True,
        )
        assert b2_receipt["signed_by_model"] == "Gemini 4 Flash"
        assert b2_receipt["passed"] is True


def main() -> None:
    tests = [
        test_1_ast_zero_crutch_pillar2_zero_violations,
        test_2_norm_shell_birth_head_init_matches_wte_l2,
        test_3_mdl_compression_loss_gradients_flow_to_gates_and_head,
        test_4_width_invariant_10x_lr_across_tiers_including_h150m,
        test_5_write_only_readout_and_zero_self_mint_bleed,
        test_6_track_b1_smoke_receipt,
        test_7_bounded_eext_ring_byte_cap_at_d768_and_telemetry,
        test_8_bounded_eext_ring_argmin_eviction_and_atomic_scrub,
        test_9_crowding_soak_50k_tokens_and_horizon_multiplier,
    ]
    for fn in tests:
        print(f"RUN {fn.__name__} ...", flush=True)
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} PILLAR II TESTS PASSED (signed_by_model=Gemini 4 Flash)", flush=True)


if __name__ == "__main__":
    main()
