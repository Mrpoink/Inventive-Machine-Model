"""Fast CPU-only verification suite (< 35s) for IMM v1.42 Track N3."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import pyarrow.parquet as pq
from tokenizers import Tokenizer
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from imm_v1_40_zero_crutch import EOS_ID  # noqa: E402
from imm_v1_40_zero_crutch.triton_kernels_1_40 import pack_tril_d, unpack_tril_d  # noqa: E402
from imm_v1_41_inhouse.track_d1_bayesian_merge import (  # noqa: E402
    bayesian_merge_l1_states,
    verify_pd_cholesky_validity,
)
from imm_v1_42_overnight.ast_zero_crutch_v142 import (  # noqa: E402
    scan_python_file_v142,
    validate_preflight_math,
)
from imm_v1_42_overnight.track_n3_code_tools_merge import (  # noqa: E402
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_TOKENIZER_PATH,
    JsonToolSchemaFSM,
    build_32_tool_catalog,
    build_preflight_math_n3,
    build_tool_calling_episodes,
    ensure_cached_benchmarks,
    grade_against_hidden_tests,
    run_zero_leakage_contamination_audit,
    score_code_fork,
    select_best_code_fork,
    validate_tool_call_json,
)


def test_ast_zero_crutch_n3_and_self() -> None:
    """Verify 0 v1.42 AST crutch/leak violations on track_n3_code_tools_merge.py and this test."""
    n3_path = PYTHON_ROOT / "imm_v1_42_overnight" / "track_n3_code_tools_merge.py"
    viols = scan_python_file_v142(n3_path)
    assert viols == [], f"AST violations in track_n3_code_tools_merge.py: {viols}"

    self_viols = scan_python_file_v142(Path(__file__))
    assert self_viols == [], f"AST violations in test_v1_42_n3.py: {self_viols}"

    src = n3_path.read_text(encoding="utf-8")
    for banned_tensor_op in (".clamp(", "torch.clamp", ".masked_fill(", ".logdet(", ".slogdet(", ".detach("):
        assert banned_tensor_op not in src, f"Forbidden tensor scaffold {banned_tensor_op} in {n3_path.name}"


def test_cached_benchmarks_and_zero_leakage_audit() -> None:
    """Verify HumanEval (164) and MBPP-Sanitized (257) parquets exist and pass zero-leakage audit."""
    he_path = DEFAULT_BENCHMARK_DIR / "humaneval_test.parquet"
    mbpp_path = DEFAULT_BENCHMARK_DIR / "mbpp_sanitized_test.parquet"
    assert he_path.is_file(), f"Missing {he_path}"
    assert mbpp_path.is_file(), f"Missing {mbpp_path}"

    he_tbl = pq.read_table(he_path)
    mbpp_tbl = pq.read_table(mbpp_path)
    assert he_tbl.num_rows == 164
    assert mbpp_tbl.num_rows == 257

    manifest = ensure_cached_benchmarks(benchmark_dir=DEFAULT_BENCHMARK_DIR)
    assert manifest["benchmarks"]["humaneval_test"]["row_count"] == 164
    assert manifest["benchmarks"]["mbpp_sanitized_test"]["row_count"] == 257
    assert manifest["leakage_violations"] == 0

    audit = run_zero_leakage_contamination_audit(
        humaneval_parquet=he_path,
        mbpp_parquet=mbpp_path,
        n_stage_e_windows=256,
    )
    assert audit["leakage_violations"] == 0
    assert audit["zero_leakage_passed"] is True


def test_preflight_math_n3_valid() -> None:
    """Verify preflight_math_n3 passes validate_preflight_math and derives O(1) vs KV & D1 speedup."""
    payload = build_preflight_math_n3()
    check = validate_preflight_math(payload)
    assert check["valid"] is True, f"Preflight validation failed: {check['errors']}"
    assert payload["track_id"] == "N3"
    assert payload["signed_by_model"] == "Gemini 4 Flash"

    vram = payload["vram_budget_mib"]
    assert 2.70 <= vram["h150m_per_fork_o1_state_mib"] <= 2.85
    assert 22.0 <= vram["h150m_b8_total_unshared_mib"] <= 22.6
    assert vram["kv_cache_8k_b8_fp16_mib"] > 2048.0
    assert payload["closed_form_derivations"]["d1_4file_theoretical_bw_speedup_x"] >= 3.0


def test_select_best_code_fork_zero_leakage_and_negative_control() -> None:
    """Verify select_best_code_fork uses only public doctests/syntax/logprob and never hidden tests."""
    sig = inspect.signature(select_best_code_fork)
    assert list(sig.parameters.keys()) == [
        "prompt_text",
        "candidate_code",
        "model_logprob",
        "epistemic_score",
    ]
    for fn in (select_best_code_fork, score_code_fork):
        fn_src = inspect.getsource(fn).lower()
        for bad in ("test_list", "hidden_test", "canonical_solution", "assertions_script", "grade_against"):
            assert bad not in fn_src

    # Positive control: public doctest in prompt_text selects working implementation
    prompt_with_doctest = (
        'def square(x: int) -> int:\n'
        '    """Return square of x.\n'
        '    >>> square(4)\n'
        '    16\n'
        '    """\n'
    )
    cands = [
        "def square(x: int) -> int:\n    return (x * x\n",  # syntax error
        "def square(x: int) -> int:\n    return x + 1\n",  # fails doctest
        "def square(x: int) -> int:\n    return x * x\n",  # passes doctest
    ]
    sel = select_best_code_fork(prompt_with_doctest, cands, [-0.1, -0.2, -0.5], [0.9, 0.9, 0.8])
    assert sel["best_index"] == 2
    assert sel["details"][0]["syntax_ok"] is False
    assert sel["details"][1]["doctest_passed"] == 0
    assert sel["details"][2]["doctest_passed"] == 1

    # Negative control: prompt WITHOUT doctests; selector must NOT peek at hidden test
    prompt_no_doctest = 'def double_even(x: int) -> int:\n    """Return 2*x if even else x."""\n'
    cand_wrong_high_lp = "def double_even(x: int) -> int:\n    return x * 2\n"
    cand_right_low_lp = "def double_even(x: int) -> int:\n    return x * 2 if x % 2 == 0 else x\n"
    sel_neg = select_best_code_fork(
        prompt_no_doctest,
        [cand_wrong_high_lp, cand_right_low_lp],
        [-0.1, -2.5],
        [0.95, 0.50],
    )
    # Must choose index 0 (higher logprob/epistemic) because hidden test is inaccessible
    assert sel_neg["best_index"] == 0

    hidden_check = "def check(candidate):\n    assert candidate(4) == 8\n    assert candidate(3) == 3\n"
    g0 = grade_against_hidden_tests(cand_wrong_high_lp, hidden_check, entry_point="double_even")
    g1 = grade_against_hidden_tests(cand_right_low_lp, hidden_check, entry_point="double_even")
    assert g0["passed"] is False
    assert g1["passed"] is True


def test_json_tool_schema_fsm_32_catalog() -> None:
    """Verify 32-tool catalog, 25% trap calibration/eval split, and FSM token masking."""
    catalog = build_32_tool_catalog()
    assert len(catalog) == 32
    cat_by_name = {t["name"]: t for t in catalog}

    calib, eval_eps = build_tool_calling_episodes(catalog, n_calib=96, n_eval=200, seed=42)
    assert len(calib) == 96
    assert len(eval_eps) == 200
    assert sum(1 for e in eval_eps if not e["answerable"]) == 50  # exact 25% traps
    assert {e["query"] for e in calib}.isdisjoint({e["query"] for e in eval_eps})

    # Verify calib and eval trap prompt banks have zero overlap, zero shared wording, and zero giveaway hints
    calib_trap_texts = {re.sub(r"^\[Ref #\d+\]\s*", "", e["query"]) for e in calib if not e["answerable"]}
    eval_trap_texts = {re.sub(r"^\[Ref #\d+\]\s*", "", e["query"]) for e in eval_eps if not e["answerable"]}
    assert len(calib_trap_texts) == 16
    assert len(eval_trap_texts) == 16
    assert calib_trap_texts.isdisjoint(eval_trap_texts)
    calib_trap_words = {w for s in calib_trap_texts for w in re.findall(r"[a-z]+", s.lower())}
    eval_trap_words = {w for s in eval_trap_texts for w in re.findall(r"[a-z]+", s.lower())}
    assert calib_trap_words.isdisjoint(eval_trap_words), f"Shared trap words: {calib_trap_words & eval_trap_words}"
    for text in calib_trap_texts | eval_trap_texts:
        low = text.lower()
        for hint in ("unavailable in catalog", "hardware/external", "unavailable", "catalog"):
            assert hint not in low, f"Giveaway hint {hint!r} found in trap prompt {text!r}"

    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
    fsm = JsonToolSchemaFSM(catalog, tok)

    # Walk FSM with constrained random valid tokens across 4 diverse tools
    for tool_idx in (0, 5, 18, 28):
        target_call = json.dumps(
            {
                "tool": catalog[tool_idx]["name"],
                "args": {
                    k: (
                        spec["enum"][0]
                        if "enum" in spec
                        else (7 if spec["type"] == "integer" else (1.5 if spec["type"] == "number" else (True if spec["type"] == "boolean" else "alpha")))
                    )
                    for k, spec in catalog[tool_idx]["properties"].items()
                },
            }
        )
        tids = tok.encode(target_call).ids
        st = fsm.initial_state()
        for tid in tids:
            mask = fsm.valid_token_mask(st, eos_id=EOS_ID)
            assert bool(mask[tid].item()), f"Valid call token {fsm.id_to_text[tid]!r} rejected at state {st}"
            st = fsm.step_text(st, fsm.id_to_text[tid])
            assert st is not None
        end_mask = fsm.valid_token_mask(st, eos_id=EOS_ID)
        assert bool(end_mask[EOS_ID].item())
        assert int(end_mask.sum().item()) == 1
        assert validate_tool_call_json(target_call, cat_by_name)["valid"] is True

    assert validate_tool_call_json('{"tool": "unknown_tool", "args": {}}', cat_by_name)["valid"] is False
    assert validate_tool_call_json('{"tool": "calc_arith", "args": {"op": "pow", "a": 1, "b": 2}}', cat_by_name)["valid"] is False


def test_d1_4file_bayesian_merge_math_and_spd() -> None:
    """Verify closed-form 4-branch L1 Bayesian merge (Lambda_sum - 3*Lambda_0) preserves SPD & orthogonal facts."""
    d_dim = 8
    gen = torch.Generator(device="cpu").manual_seed(17)
    q_mat = torch.linalg.qr(torch.randn((d_dim, d_dim), generator=gen, dtype=torch.float32))[0]

    lam_0 = torch.eye(d_dim, dtype=torch.float32) * 0.5
    l_0_vec = pack_tril_d(torch.linalg.cholesky(lam_0), d_dim).view(1, 1, 1, 36)
    mu_0 = torch.zeros((1, 1, 1, d_dim), dtype=torch.float32)

    branches = []
    expected_lam = -3.0 * lam_0
    expected_eta = torch.zeros((d_dim,), dtype=torch.float32)
    for k in range(4):
        u_k = q_mat[:, k]
        w_k = 40.0
        target_vec = (float(k + 1) * 1.5) * u_k
        lam_k = lam_0 + w_k * torch.outer(u_k, u_k)
        eta_k = w_k * torch.outer(u_k, u_k) @ target_vec
        mu_k = torch.linalg.solve(lam_k, eta_k).view(1, 1, 1, d_dim)
        l_k_vec = pack_tril_d(torch.linalg.cholesky(lam_k), d_dim).view(1, 1, 1, 36)
        branches.append({"mu": mu_k, "L": l_k_vec})
        expected_lam = expected_lam + lam_k
        expected_eta = expected_eta + eta_k

    merged = bayesian_merge_l1_states({"mu": mu_0, "L": l_0_vec}, branches, lambda_min=1e-4)
    l_m_mat = unpack_tril_d(merged["L"], d_dim, apply_softplus_diag=False)[0, 0, 0]
    lam_m = l_m_mat @ l_m_mat.T
    assert torch.allclose(lam_m, expected_lam, atol=1e-4, rtol=1e-4)

    expected_mu = torch.linalg.solve(expected_lam, expected_eta)
    got_mu = merged["mu"][0, 0, 0]
    assert torch.allclose(got_mu, expected_mu, atol=1e-4, rtol=1e-4)

    pd_res = verify_pd_cholesky_validity({"layer_states": ((merged["mu"], merged["L"]),), "l1_indices": [0]})
    assert pd_res["pd_validity_rate"] == 1.0


def test_sandbox_blocks_unsafe_candidate_code() -> None:
    """Verify AST pre-check and sandbox block unsafe imports/calls in candidate code."""
    prompt_with_doctest = (
        'def pwn(x: int) -> int:\n'
        '    """Return x.\n'
        '    >>> pwn(1)\n'
        '    1\n'
        '    """\n'
    )
    hidden_check = "def check(candidate):\n    assert candidate(1) == 1\n"
    unsafe_candidates = [
        'import os\ndef pwn(x: int) -> int:\n    os.system("echo pwn")\n    return x\n',
        'def pwn(x: int) -> int:\n    return len(open("/etc/passwd").read()) + x\n',
        'def pwn(x: int) -> int:\n    return __import__("os").getpid() + x\n',
        'def pwn(x: int) -> int:\n    return eval("1") + x - 1\n',
    ]
    for bad_code in unsafe_candidates:
        sc = score_code_fork(prompt_with_doctest, bad_code, -0.1, 0.9)
        assert sc["doctest_passed"] == 0
        assert sc["runtime_fault"] is True
        gr = grade_against_hidden_tests(bad_code, hidden_check, entry_point="pwn")
        assert gr["passed"] is False
        assert "unsafe_candidate_code" in gr["error"]


def main() -> None:
    tests = [
        test_ast_zero_crutch_n3_and_self,
        test_cached_benchmarks_and_zero_leakage_audit,
        test_preflight_math_n3_valid,
        test_select_best_code_fork_zero_leakage_and_negative_control,
        test_sandbox_blocks_unsafe_candidate_code,
        test_json_tool_schema_fsm_32_catalog,
        test_d1_4file_bayesian_merge_math_and_spd,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TRACK N3 CPU TESTS PASSED (signed: Gemini 4 Flash)")


if __name__ == "__main__":
    main()
