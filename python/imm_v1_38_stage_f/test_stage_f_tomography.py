"""CPU-Only Unit & Smoke Test Suite for IMM v1.38 Stage F White-Box Mechanistic Tomography."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

from imm_v1_36_scaling.models_1_36 import enforce_strict_fp32
from imm_v1_38_precursor.models_1_38 import _fp64_linear
from imm_v1_38_stage_e.e2_evaluators import compute_model_param_sha256
from imm_v1_38_stage_f import SCHEMA_TOMOGRAPHY_SUMMARY, SCHEMA_XRAY_TRACE, SIGNED_BY_MODEL
from imm_v1_38_stage_f.probes_f1_f8 import (
    build_f3_concept_dataset,
    compute_sequence_grouped_folds,
    probe_f1_logit_lens,
    probe_f2_booth_transplant,
    probe_f3_booth_decoder_and_probes,
    probe_f4_spd8_knockout,
)
from imm_v1_38_stage_f.run_stage_f_tomography import run_tomography_suite
from imm_v1_38_stage_f.tomography_core import (
    TomographyConfig,
    instrumented_encode_prefix,
    instrumented_forward,
    instrumented_query_from_state,
    load_imm_purelm_checkpoint,
    transplant_booth_into_state,
)
from imm_v1_38_stage_f.xray_trace import run_xray_trace


def test_ast_zero_scaffold_tomography_core() -> None:
    """Verify tomography_core.py contains zero banned AST scaffold ops."""
    core_path = Path(__file__).resolve().parent / "tomography_core.py"
    tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=core_path.name)
    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_", "detach", "detach_",
        "round", "floor", "ceil", "trunc", "argmax",
    }
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    violations: list[str] = []
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            violations.append(f"line {ln}: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden_calls:
            violations.append(f"line {ln}: {node.id}")
    assert not violations, f"AST zero-scaffold violations in tomography_core.py: {violations}"


def test_instrumented_forward_parity_stage_c_and_e() -> None:
    """(a) Instrumented forward matches native IMM-PureLM.forward_lm() to < 1e-4 on 2k and 16k checkpoints."""
    enforce_strict_fp32()
    for cid in ("stage_c_M_1M", "stage_e_M_1M"):
        lc = load_imm_purelm_checkpoint(cid)
        x = torch.randint(4, lc.vocab_size, (2, 24))
        with torch.no_grad():
            logits_native, _ = lc.model.forward_lm(x)
            logits_inst, trace = instrumented_forward(lc.model, x, TomographyConfig(mode="intact"))
        max_diff = float((logits_native - logits_inst).abs().max().item())
        assert max_diff < 1e-4, f"{cid}: max_logit_diff={max_diff} >= 1e-4"
        # Also verify split encode + query matches full forward
        st = instrumented_encode_prefix(lc.model, x[:, :16])
        logits_q, _ = instrumented_query_from_state(lc.model, x[:, 16:], st)
        split_diff = float((logits_native[:, 16:, :] - logits_q).abs().max().item())
        assert split_diff < 1e-4, f"{cid}: split_diff={split_diff} >= 1e-4"
        assert len(trace["per_layer"]) >= 1


def test_f1_causal_additivity_invariant() -> None:
    """(b) Non-tautological true head-space telescoping in F1 matching native forward_lm() pre-head (< 1e-5)."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    m = lc.model
    x = torch.randint(4, lc.vocab_size, (2, 16))
    with torch.no_grad():
        valid = x != 0
        emb = m.emb(x) * valid.unsqueeze(-1).to(dtype=m.emb.weight.dtype)
        h_stem_nat = m.stem(emb, valid)
        h_l0_nat, _ = m.l0_rot(h_stem_nat, valid, init_state=None)
        h_l1_nat, _ = m.layers[0](h_stem_nat, valid, init_state=None, eager_reference=True)
        pre_head_native = (
            m.l1_scale * m.ln_out(h_l1_nat)
            + _fp64_linear(m.ln_l0(h_l0_nat), m.l0_proj)
            + _fp64_linear(m.ln_stem(h_stem_nat), m.stem_proj)
        )
        logits_nat, _ = m.forward_lm(x)
        _, tr = instrumented_forward(m, x, TomographyConfig(mode="intact"))

    pl0 = tr["per_layer"][0]
    hl = tr["head_logits"]
    telescoped_pre = pl0["resid_in"] + pl0["delta_l0"] + pl0["delta_l1"] + pl0["delta_ffn"]
    assert float((pl0["resid_out"] - pre_head_native).abs().max().item()) < 1e-5
    assert float((telescoped_pre - pre_head_native).abs().max().item()) < 1e-5
    telescoped_logits = hl["logits_base"] + hl["logits_l0"] + hl["logits_l1"] + hl["logits_ffn"]
    assert float((logits_nat - telescoped_logits).abs().max().item()) < 1e-5

    f1 = probe_f1_logit_lens(lc, smoke=True)
    assert f1["max_additivity_err"] < 1e-5, f"Head-space telescoping error {f1['max_additivity_err']} >= 1e-5"
    for fam_res in f1["families"].values():
        assert len(fam_res["per_layer"]) >= 1
        for pl in fam_res["per_layer"]:
            assert pl["additivity_max_err"] < 1e-5
            assert pl["head_vec_telescoping_err"] < 1e-5
            assert pl["kl_to_final"] < 1e-5
            assert pl["top1_agreement"] > 0.999
            assert pl["stem_kl_to_final"] > 0.0
            share_sum = pl["l0_logit_share"] + pl["l1_logit_share"] + pl["ffn_logit_share"]
            assert abs(share_sum - 1.0) < 1e-4


def test_f2_zero_state_leakage_transplant() -> None:
    """(c) F2 zero state leakage: Run A state untouched & other booths untouched on transplant."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    ids_a = torch.tensor([lc.tokenizer.encode("Alice lives in Paris.", add_bos=True)], dtype=torch.long)
    ids_b = torch.tensor([lc.tokenizer.encode("Alice lives in Tokyo.", add_bos=True)], dtype=torch.long)
    st_a = instrumented_encode_prefix(lc.model, ids_a)
    st_b = instrumented_encode_prefix(lc.model, ids_b)

    snap_a = [tuple(t.clone() for t in lt) for lt in st_a["layer_states"]]
    snap_b = [tuple(t.clone() for t in lt) for lt in st_b["layer_states"]]

    st_trans = transplant_booth_into_state(st_a, st_b, layer=0, head=1, booth=3)
    # Run A and original Run B must be completely unmutated
    for lt_cur, lt_orig in zip(st_a["layer_states"], snap_a):
        for t1, t2 in zip(lt_cur, lt_orig):
            assert torch.equal(t1, t2), "Run A state mutated during transplant!"
    for lt_cur, lt_orig in zip(st_b["layer_states"], snap_b):
        for t1, t2 in zip(lt_cur, lt_orig):
            assert torch.equal(t1, t2), "Run B state mutated during transplant!"

    # Only (head=1, booth=3) changed in st_trans vs st_b
    _, occ_b, k_b, v_b, el_b, *_ = st_b["layer_states"][0]
    _, occ_t, k_t, v_t, el_t, *_ = st_trans["layer_states"][0]
    for h_i in range(occ_b.shape[1]):
        for b_i in range(occ_b.shape[2]):
            if h_i == 1 and b_i == 3:
                continue
            assert torch.equal(occ_b[:, h_i, b_i], occ_t[:, h_i, b_i])
            assert torch.equal(k_b[:, h_i, b_i], k_t[:, h_i, b_i])
            assert torch.equal(v_b[:, h_i, b_i], v_t[:, h_i, b_i])
            assert torch.equal(el_b[:, h_i, b_i], el_t[:, h_i, b_i])

    f2 = probe_f2_booth_transplant(lc, smoke=True)
    assert f2["zero_state_leakage"] is True


def test_f3_sequence_grouped_cv_zero_leakage() -> None:
    """Verify F3 uses sequence-grouped 5-fold CV with train_seq_ids.isdisjoint(val_seq_ids) for every task."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    ds = build_f3_concept_dataset(lc, smoke=True)
    assert ds["n_sequences"] >= 10
    seq_ids = ds["seq_ids"]
    folds, fold_pairs = compute_sequence_grouped_folds(seq_ids, n_folds=5)
    assert len(fold_pairs) == 5
    for f in range(5):
        train_seq_ids = {int(s) for s in seq_ids[folds != f]}
        val_seq_ids = {int(s) for s in seq_ids[folds == f]}
        assert len(val_seq_ids) >= 2
        assert train_seq_ids.isdisjoint(val_seq_ids), f"Sequence leakage in fold {f}"

    f3 = probe_f3_booth_decoder_and_probes(lc, smoke=True)
    assert f3["cv_grouping"] == "by_sequence_id"
    assert f3["zero_seq_leakage_verified"] is True
    assert f3["n_sequences"] >= 10
    for task_name in ("entity_var_id", "syntax_indent_depth", "recency_lag_bucket", "evicted_vs_retained"):
        task_res = f3["linear_concept_probes"][task_name]
        for rep_name in ("L0", "L1_mu", "L1_diag_sigma"):
            assert task_res[rep_name]["cv_grouping"] == "by_sequence_id"
            assert task_res[rep_name]["zero_seq_leakage_verified"] is True
            assert task_res[rep_name]["n_groups"] >= 10


def test_f4_cholesky_spd_validity() -> None:
    """(d) Strict Cholesky SPD validity under diag_spd8_only / iso_spd8 / identity_spd8."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    x = torch.randint(4, lc.vocab_size, (1, 16))
    for mode in ("intact", "diag_spd8_only", "iso_spd8", "identity_spd8"):
        _, trace = instrumented_forward(lc.model, x, TomographyConfig(mode=mode, record_per_token_cabinet=True))
        sig = trace["telemetry"]["Sigma_8x8"].to(torch.float64)
        eigs = torch.linalg.eigvalsh(sig)
        assert float(eigs.min().item()) > 0.0, f"{mode}: non-positive eigenvalue {eigs.min().item()}"
        assert not torch.isnan(sig).any() and not torch.isinf(sig).any()
        chol = torch.linalg.cholesky(sig)
        assert not torch.isnan(chol).any()
        if mode == "diag_spd8_only":
            offdiag = sig - torch.diag_embed(torch.diagonal(sig, dim1=-2, dim2=-1))
            assert float(offdiag.abs().max().item()) < 1e-6

    f4 = probe_f4_spd8_knockout(lc, smoke=True)
    assert f4["cholesky_spd_ok"] is True


def test_smoke_all_probes_and_xray_under_15s() -> None:
    """(e, f) Zero-grad SHA-256 unchanged + smoke run of F1..F8 & xray_trace CLI on stage_e_M_1M in < 15s."""
    t0 = time.perf_counter()
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    sha_before = compute_model_param_sha256(lc.model)

    # Test suite CLI runner (internally runs run_zero_grad_verified across all F1..F8)
    with tempfile.TemporaryDirectory() as td:
        summary = run_tomography_suite(
            pass_name="pass1_cpu",
            out_dir=Path(td),
            models=["stage_e_M_1M"],
            max_lag=64,
            smoke=True,
        )
        assert summary["schema"] == SCHEMA_TOMOGRAPHY_SUMMARY
        assert summary["zero_grad_enforced"] is True
        assert summary["signed_by_model"] == SIGNED_BY_MODEL
        ckpt_res = summary["checkpoints"]["stage_e_M_1M"]
        assert ckpt_res["meta"]["param_sha256"] == sha_before
        for k in ("f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"):
            assert k in ckpt_res
        assert (Path(td) / "stage_e_M_1M.json").exists()
        assert (Path(td) / "stage_f_pass1_summary.json").exists()

    assert compute_model_param_sha256(lc.model) == sha_before

    # Test xray_trace (both direct and CLI) including mute_booth + --compare-intact
    xr = run_xray_trace(
        checkpoint_id="stage_e_M_1M",
        prompt="Fact: Alice lives in Paris. def f(x): return x + 1",
        mode="mute_booth",
        mute_layer=0,
        mute_head=0,
        mute_booth=2,
        compare_intact=True,
        loaded_ckpt=lc,
    )
    assert xr["schema"] == SCHEMA_XRAY_TRACE
    assert xr["zero_grad_enforced"] is True
    assert xr["signed_by_model"] == SIGNED_BY_MODEL
    assert len(xr["top_next_tokens"]) == 10
    assert len(xr["layer_logit_lens"]) >= 1
    ll0 = xr["layer_logit_lens"][0]
    assert set(ll0.keys()) == {
        "layer", "kl_to_final", "l0_share", "l1_share", "ffn_share",
        "top_resid_tok", "top_l0_tok", "top_l1_tok",
    }
    assert ll0["kl_to_final"] < 1e-5
    assert ll0["top_resid_tok"] == xr["top_next_tokens"][0]["token"]
    assert len(xr["cabinets"]) == int(lc.model.layers[0].h_cab)

    # CLI check for xray_trace
    cmd = [
        sys.executable,
        "-m",
        "imm_v1_38_stage_f.xray_trace",
        "--checkpoint-id",
        "stage_e_M_1M",
        "--prompt",
        "Alice lives in Paris.",
        "--mode",
        "intact",
        "--max-tokens",
        "32",
    ]
    sub_env = dict(os.environ)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    sub_env["OMP_NUM_THREADS"] = "4"
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=sub_env)
    cli_json = json.loads(proc.stdout)
    assert cli_json["schema"] == SCHEMA_XRAY_TRACE
    assert cli_json["elapsed_ms"] < 3500.0, f"xray_trace too slow: {cli_json['elapsed_ms']} ms"

    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Smoke test suite exceeded 15s budget: {elapsed:.2f}s"


if __name__ == "__main__":
    test_ast_zero_scaffold_tomography_core()
    test_instrumented_forward_parity_stage_c_and_e()
    test_f1_causal_additivity_invariant()
    test_f2_zero_state_leakage_transplant()
    test_f3_sequence_grouped_cv_zero_leakage()
    test_f4_cholesky_spd_validity()
    test_smoke_all_probes_and_xray_under_15s()
    print("ALL STAGE F TOMOGRAPHY TESTS PASSED (100% PASS) — Signed by Gemini 4 Flash")
