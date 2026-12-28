"""CPU unit & smoke integration tests for IMM v1.41 Pillar I (Tracks A1, A2, A3)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_40_zero_crutch import VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BlockwiseInt8AdamW,
    V140_TIERS,
    active_non_emb_params_v140,
    build_v140_model,
)
from imm_v1_41_inhouse.ast_zero_crutch_v141 import (
    compute_v141_o1_state_bytes,
    scan_python_file,
)
from imm_v1_41_inhouse.track_a1_continual import (
    ActivationNullSpaceProjector,
    FisherCurvatureAnchor,
    build_a1_continual_optimizer,
    run_track_a1,
)
from imm_v1_41_inhouse.track_a2_organ_alloc import (
    build_asymmetric_v141_model,
    build_iso_byte_layouts,
    run_track_a2,
)
from imm_v1_41_inhouse.track_a3_tensorcore_wsd import (
    SinglePassWSDStreamer,
    run_parity_and_stress,
    run_track_a3,
    wsd_lr_multiplier,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PILLAR1_DIR = REPO_ROOT / "python" / "imm_v1_41_inhouse"
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")


def test_ast_zero_crutch_pillar1_files() -> None:
    targets = [
        PILLAR1_DIR / "track_a1_continual.py",
        PILLAR1_DIR / "track_a2_organ_alloc.py",
        PILLAR1_DIR / "track_a3_tensorcore_wsd.py",
        Path(__file__).resolve(),
    ]
    for path in targets:
        violations = scan_python_file(path)
        assert violations == [], f"AST violations in {path.name}: {violations}"


def test_a1_null_space_fisher_and_transport_damping(tmp_path: Path) -> None:
    torch.manual_seed(14111)
    model = build_v140_model(tier_name="XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
    cal_batches = torch.randint(12, VOCAB_SIZE_V140, (2, 9), dtype=torch.long)

    # 1. Null-space projector orthogonality + sequential Task A accumulation
    proj = ActivationNullSpaceProjector(block_size=64, gamma=1e-4)
    cal_stats = proj.calibrate(model, cal_batches, batch_size=2)
    assert cal_stats["calibrated_projections"] > 0
    assert proj.orthogonality_ratio() < 0.05

    task_a_batches = torch.randint(12, VOCAB_SIZE_V140, (2, 9), dtype=torch.long)
    acc_stats = proj.calibrate(model, task_a_batches, batch_size=2, accumulate=True)
    assert acc_stats["accumulated"] is True
    assert proj.orthogonality_ratio() < 0.05

    # Verify gradient projection suppresses component along calibrated covariance C_l
    model.zero_grad(set_to_none=True)
    _, info = model.forward_lm(cal_batches[:2, :-1], targets=cal_batches[:2, 1:], debug_fp32=True)
    info["ce_loss"].backward()
    ff1_w = model.layers[0].ff1.weight
    assert ff1_w.grad is not None
    c_blk = proj.cov_blocks["layers.0.ff1.weight"][0].float()
    g_before = ff1_w.grad[:, :64].clone().float()
    norm_before = float(torch.linalg.norm(g_before @ c_blk).item())
    proj.project_gradients()
    g_after = ff1_w.grad[:, :64].clone().float()
    norm_after = float(torch.linalg.norm(g_after @ c_blk).item())
    assert norm_after < 0.05 * norm_before

    # 2. Fisher exclusion of birth_gate_proj & birth_head + Int8AdamW dequantization
    opt_int8 = BlockwiseInt8AdamW(model.parameters(), lr=1e-3)
    opt_int8.step()
    opt_sd = opt_int8.state_dict()
    fisher = FisherCurvatureAnchor(lambda_fisher=1.0)
    f_info = fisher.initialize(model, cal_batches, opt_state_dict=opt_sd, batch_size=2)
    assert f_info["source"] == "checkpoint_optimizer_v_hat_pre"
    for k in list(fisher.theta_0.keys()) + list(fisher.v_hat_pre.keys()):
        assert "birth_head" not in k
        assert "birth_gate_proj" not in k

    # Perturbing birth params must yield zero Fisher penalty; perturbing ff1 yields positive penalty
    with torch.no_grad():
        model.birth_gate_proj.weight.add_(0.5)
        model.birth_head.w_down.weight.add_(0.5)
    assert abs(float(fisher.penalty_loss(model).item())) <= 1e-8
    with torch.no_grad():
        model.layers[0].ff1.weight.add_(0.25)
    assert float(fisher.penalty_loss(model).item()) > 0.0
    acc_f = fisher.accumulate_task(model, task_a_batches, batch_size=2)
    assert acc_f["accumulated_tensors"] == len(fisher.v_hat_pre)
    for k in fisher.v_hat_pre:
        assert "birth_head" not in k
        assert "birth_gate_proj" not in k

    # 3. 0.05x transport LR damping
    opt_a1 = build_a1_continual_optimizer(
        model, lr_base=1e-3, transport_lr_mult=0.05, use_transport_decoupling=True
    )
    opt_unc = build_a1_continual_optimizer(
        model, lr_base=1e-3, transport_lr_mult=0.05, use_transport_decoupling=False
    )
    lr_t_a1 = [g["lr"] for g in opt_a1.param_groups if g.get("role") == "transport"]
    lr_t_unc = [g["lr"] for g in opt_unc.param_groups if g.get("role") == "transport"]
    assert lr_t_a1 and lr_t_unc
    assert abs(max(lr_t_a1) - 0.05 * max(lr_t_unc)) <= 1e-6 * max(lr_t_unc)

    # 4. End-to-end --smoke receipt
    if DEFAULT_TOK_PATH.exists():
        receipt = run_track_a1(
            tier="XS_250k",
            init_ckpt=None,
            stage_e_corpus_dir=DEFAULT_CORPUS_DIR,
            tok_path=DEFAULT_TOK_PATH,
            out_dir=tmp_path / "a1_smoke",
            device_str="cpu",
            steps_per_task=1,
            cal_tokens=16,
            seed=14101,
            smoke=True,
        )
        assert receipt["signed_by_model"] == "Gemini 4 Flash"
        assert receipt["replay_mix"] == 0.0
        assert set(receipt["arms"].keys()) == {"a1_full", "unconstrained_adamw", "permuted_falsification"}
        assert "falsification_val_delta_pct" in receipt["gate_g_a1_criteria"]
        assert "falsification_task_a_drop_pp" in receipt["gate_g_a1_criteria"]
        assert (tmp_path / "a1_smoke" / "gate_g_a1_receipt.json").exists()


def test_a2_iso_byte_asymmetric_organ_allocation(tmp_path: Path) -> None:
    layouts = build_iso_byte_layouts(n_layers=8, base_booths=8)
    assert layouts["Arch-U"] == [8] * 8
    assert layouts["Arch-M"] == [0, 0, 16, 16, 16, 16, 0, 0]
    assert layouts["Arch-P"] == [4, 4, 12, 12, 12, 12, 4, 4]

    # Verify H_150M O(1) bytes stay identical across Arch-U/M/P for asymmetric L0+L1 and <= 2.80 MiB for Arch-M
    h_cfg = V140_TIERS["H_150M"]
    h_layouts = build_iso_byte_layouts(n_layers=h_cfg["n_layers"], base_booths=h_cfg["n_booths"])
    h_bytes = [
        compute_v141_o1_state_bytes(
            n_layers=h_cfg["n_layers"],
            h_rot=h_cfg["H_rot"],
            h_delta=h_cfg["H_delta"],
            d_head=h_cfg["d_head"],
            booths_per_layer=bpl,
            h_l1=h_cfg["H_L1"],
            d_model=h_cfg["d_model"],
            n_l0_layers=h_cfg["n_layers"],
        )["total_o1_state_bytes"]
        for bpl in h_layouts.values()
    ]
    assert len(set(h_bytes)) == 1
    h_arch_m_interleaved = compute_v141_o1_state_bytes(
        n_layers=h_cfg["n_layers"],
        h_rot=h_cfg["H_rot"],
        h_delta=h_cfg["H_delta"],
        d_head=h_cfg["d_head"],
        booths_per_layer=h_layouts["Arch-M"],
        h_l1=h_cfg["H_L1"],
        d_model=h_cfg["d_model"],
    )["total_o1_state_bytes"]
    assert h_arch_m_interleaved <= int(2.80 * 1024 * 1024)

    xs_layouts = build_iso_byte_layouts(n_layers=4, base_booths=8)
    m_u = build_asymmetric_v141_model("XS_250k", xs_layouts["Arch-U"], device="cpu")
    budget_u = active_non_emb_params_v140(m_u)["total"]
    m_m = build_asymmetric_v141_model(
        "XS_250k", xs_layouts["Arch-M"], device="cpu", reinvest_middle_ffn_to_budget=budget_u
    )
    m_p = build_asymmetric_v141_model(
        "XS_250k", xs_layouts["Arch-P"], device="cpu", reinvest_middle_ffn_to_budget=budget_u
    )

    assert m_u.o1_state_bytes() == m_m.o1_state_bytes() == m_p.o1_state_bytes()
    assert active_non_emb_params_v140(m_m)["total"] <= budget_u
    assert active_non_emb_params_v140(m_p)["total"] <= budget_u

    # Verify Arch-M has zero L1/K2 launches in outer quarters (layers 0 and 3)
    xb = torch.randint(12, VOCAB_SIZE_V140, (2, 16), dtype=torch.long)
    m_u.reset_k2_launch_counters()
    m_m.reset_k2_launch_counters()
    _, info_u = m_u.forward_lm(xb, debug_fp32=True)
    _, info_m = m_m.forward_lm(xb, debug_fp32=True)
    assert m_u.k2_launches_by_layer() == [1, 1, 1, 1]
    assert m_m.k2_launches_by_layer() == [0, 1, 1, 0]
    assert info_m["k2_launches"] == 2 and info_u["k2_launches"] == 4

    # End-to-end --smoke receipt
    if DEFAULT_TOK_PATH.exists():
        receipt = run_track_a2(
            tier="XS_250k",
            stage_e_corpus_dir=DEFAULT_CORPUS_DIR,
            tok_path=DEFAULT_TOK_PATH,
            out_dir=tmp_path / "a2_smoke",
            device_str="cpu",
            tokens=128,
            seed=14102,
            smoke=True,
        )
        assert receipt["signed_by_model"] == "Gemini 4 Flash"
        assert receipt["gate_g_a2_criteria"]["o1_state_bytes_exact_match"] is True
        assert receipt["gate_g_a2_criteria"]["total_params_le_arch_u"] is True
        assert (tmp_path / "a2_smoke" / "gate_g_a2_receipt.json").exists()


def test_a3_block_associative_k2_parity_stress_and_wsd(tmp_path: Path) -> None:
    # 1. WSD LR multiplier curve (warmup -> plateau -> on-demand 15% decay)
    assert abs(wsd_lr_multiplier(0, warmup_steps=10, decay_start_step=None) - 0.1) <= 1e-6
    assert abs(wsd_lr_multiplier(9, warmup_steps=10, decay_start_step=None) - 1.0) <= 1e-6
    assert abs(wsd_lr_multiplier(500, warmup_steps=10, decay_start_step=None) - 1.0) <= 1e-6
    assert abs(wsd_lr_multiplier(100, warmup_steps=10, decay_start_step=100) - 1.0) <= 1e-6
    assert abs(wsd_lr_multiplier(115, warmup_steps=10, decay_start_step=100, min_lr_ratio=0.1) - 0.1) <= 1e-6

    # 2. Single-pass deduplicated shard streamer (epochs <= 1.0 guard)
    shard_p = tmp_path / "shard0.bin"
    doc_a = np.arange(12, 12 + 33, dtype=np.uint16)
    doc_b = np.arange(100, 100 + 33, dtype=np.uint16)
    # Write [doc_a, doc_a (duplicate!), doc_b, doc_a (duplicate!)]
    np.concatenate([doc_a, doc_a, doc_b, doc_a]).tofile(shard_p)
    streamer = SinglePassWSDStreamer(shard_paths=[shard_p], seq_len=32, batch_size=1, seed=14103)
    b1 = streamer.next_batch(torch.device("cpu"))
    b2 = streamer.next_batch(torch.device("cpu"))
    assert b1.shape == (1, 33) and b2.shape == (1, 33)
    assert streamer.duplicates_skipped >= 1
    assert streamer.epochs_consumed <= 1.0
    got_stop = False
    try:
        streamer.next_batch(torch.device("cpu"))
    except StopIteration:
        got_stop = True
    assert got_stop, "Expected StopIteration at end of single-pass corpus"

    # 3. Forward+backward parity + 200-step CPU smoke high-norm PD/NaN stress + H_150M bench + WSD --smoke receipt
    receipt = run_track_a3(
        mode="all",
        stage_e_corpus_dir=DEFAULT_CORPUS_DIR,
        out_dir=tmp_path / "a3_smoke",
        device_str="cpu",
        seed=14103,
        smoke=True,
    )
    ps = receipt["parity_and_stress"]
    assert ps["parity_passed"] is True
    assert ps["max_abs_err"] <= 1e-3
    assert ps["stress_steps"] >= 200
    assert ps["nan_faults"] == 0
    assert ps["non_pd_faults"] == 0
    assert ps["stress_passed"] is True
    assert receipt["signed_by_model"] == "Gemini 4 Flash"
    assert receipt["wsd_proxy"]["epochs_le_1_0"] is True
    assert "h150m_speedup_ge_1_20x_and_tok_s_gt_10500" in receipt["gate_g_a3_criteria"]
    assert (tmp_path / "a3_smoke" / "gate_g_a3_receipt.json").exists()
    parsed = json.loads((tmp_path / "a3_smoke" / "gate_g_a3_receipt.json").read_text(encoding="utf-8"))
    assert parsed["signed_by_model"] == "Gemini 4 Flash"


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        test_ast_zero_crutch_pillar1_files()
        test_a1_null_space_fisher_and_transport_damping(tp)
        test_a2_iso_byte_asymmetric_organ_allocation(tp)
        test_a3_block_associative_k2_parity_stress_and_wsd(tp)
    print(json.dumps({"tests_passed": 4, "passed": True, "signed_by_model": "Gemini 4 Flash"}, indent=2))


if __name__ == "__main__":
    main()
