"""Mandatory 1.11:2 Mechanistic X-Ray Diagnostics."""

from __future__ import annotations

from typing import Any


def compute_xray_v111(
    p12: dict[str, Any],
    p3: dict[str, Any],
    ast_violations: list[str],
    purity_violations: list[str],
) -> dict[str, Any]:
    arms = p12["arms"]
    imm = arms["1.11-Qwen3-IMMv2-Hybrid"]
    gdn = arms["1.11-Qwen3-GatedDeltaNet-Adapter"]
    nomem = arms["1.11-Qwen3-NoMemory"]
    rag = arms["1.11-Qwen3-TurnRAG-Top4"]
    lex = arms["0p-Lexical-Empirical"]

    ab_gain = float(imm["p2"]["text_acc"] - max(nomem["p2"]["text_acc"], gdn["p2"]["text_acc"]))
    lex_max = float(max(lex["p1"]["text_acc"], lex["p2"]["text_acc"]))

    return {
        "snr_state_over_phrasing": float(p3["snr_state_over_phrasing"]),
        "e_obs_erank": float(p3["e_obs_erank"]),
        "active_cabs_per_stream": float(p12["checks"]["active_cabs_prose_mean"]),
        "propara_mdl_auroc": float(p3["mdl_auroc"]),
        "turnrag_stale_anecdote_err": float(rag["p1"]["stale_anecdote_err"]),
        "imm_unseen_chain_acc": float(imm["p1"]["text_acc"]),
        "ab_composition_gain": ab_gain,
        "zero_mem_ppl_drift_pct": float(imm["zero_mem_ppl_drift_pct"]),
        "standalone_gen_chat_ppl_drift_pct": float(imm["standalone_gen_chat_ppl_drift_pct"]),
        "lexical_shortcut_held_acc": lex_max,
        "future_peek_err": float(p12["checks"]["future_peek_err"]),
        "y_test_scramble_gap": float(p12["checks"]["y_test_scramble_gap"]),
        "zero_oracle_ast_violations": list(ast_violations),
        "v112_purity_violations": list(purity_violations),
    }
