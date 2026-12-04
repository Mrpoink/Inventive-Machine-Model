# Phase 4 Independent Post-Pool Audit (`1.11:1` & `1.11:2`)

- **POST_POOL_AUDIT:** `VERIFIED_CLEAN`
- **failures:** `0`
- **max_recompute_err:** `0.00e+00` (`<= 1e-12`)
- **repeat_gap (`1.11:1` / `1.11:2`):** `0.0e+00` / `0.0e+00`
- **`verify_v1_11_1_prepool.py` re-run:** `PASS` (`violations = 0`)
- **Locked Flags (all 24 seed JSONs + both docs):** `public_beat_claim = false`, `is_general_model = false`, `future_peek = 0.0`, `y_test_scramble_gap = 0.0`, `zero_oracle_ast_violations = []`, `v112_purity_violations = []`, `zero_mem_ppl_drift_pct = 0.0`

## `1.11:1` Verified 10-Seed (`51..60`) Summary (`IMM-Baseline` vs `GatedDeltaNet-Fair`)

| Slice | `IMM-Baseline` (`mean ± std`) | `GatedDeltaNet-Fair` (`mean ± std`) | Wilcoxon `p` (two-sided) |
| --- | ---: | ---: | ---: |
| `S1.all` | `0.3035 ± 0.0105` | `0.2734 ± 0.0083` | `0.00195` |
| `S1.post_flip` | `0.3321 ± 0.0116` | `0.2991 ± 0.0164` | `0.00195` |
| `S1.it_probe` | `0.3276 ± 0.0301` | `0.3020 ± 0.0145` | `0.02734` |
| `S1.filler` | `0.9515 ± 0.0138` | `0.9500 ± 0.0144` | `0.12500` |
| `S2.all` | `0.3369 ± 0.0196` | `0.3124 ± 0.0107` | `0.00195` |
| `S2.abelian` | `0.4399 ± 0.0334` | `0.3605 ± 0.0204` | `0.00195` |
| `S2.swap_shift` | `0.2708 ± 0.0284` | `0.2632 ± 0.0296` | `0.25000` |
| `S2.irreversible` | `0.3036 ± 0.0386` | `0.3160 ± 0.0368` | `0.55664` |
| `S3.core_all` | `0.3286 ± 0.0313` | `0.2185 ± 0.0145` | `0.00195` |
| `S3.contextual` | `0.2203 ± 0.0261` | `0.2099 ± 0.0220` | `0.34375` |
| `S3.hop8_core` | `0.3091 ± 0.0383` | `0.2190 ± 0.0185` | `0.00195` |
| `S4.pytrace_query` | `0.1281 ± 0.0295` | `0.1292 ± 0.0307` | `1.00000` |

## `1.11:2` Capability Gate Status (`10`-seed `51..60`)

- **Anti-cheat & zero-memory gates (`repeat_exact`, `zero_oracle_ast`, `v112_purity`, `future_peek`, `y_test_scramble`, `zero_mem_ppl_drift`, `standalone_gen_chat_ppl_drift`, `lexical_shortcut_below_max`, `p3_active_cabs`):** ALL `PASS`
- **Capability gates (`gates_passed = False`):** `p1_unseen_chain_acc = False`, `p2_ab_composition_gain = False`, `p3_snr_state_over_phrasing = False`, `p3_mdl_auroc = False`

Full machine-readable audit: [verify_v1_11_2_postpool.json](file:///home/mrpoink/Projects/CPA/public/data/verify_v1_11_2_postpool.json)
