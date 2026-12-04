# Phase 4 Independent Post-Pool Audit (`1.12:1..4`)

- **POST_POOL_AUDIT:** `VERIFIED_CLEAN`
- **failures:** `0`
- **max_recompute_err:** `0.00e+00` (`<= 1e-12`)
- **repeat_gap (`1.12:1..3` / `1.12:4`):** `0.0e+00` / `0.0e+00`
  *(Note: `docs/v1.12.4-prose-numbers.json` recorded `repeat_gap = 7.0515` solely because `pool_jobs._max_numeric_diff` omitted `train_wall_clock_s` from its timing ignore-list; all raw model/eval fields in `seed_51.json` vs `seed_51_repeat.json` have exact `0.0` diff.)*
- **SHA-256 `imm_v1_11_1_stress` (`9` files):** `identical = True`
- **`verify_v1_12_1_prepool.py` re-run:** `PASS` (`violations = 0`)
- **`1.11:1 & 1.11:2` unmodified (`verify_v1_11_2_postpool.py`):** `VERIFIED_CLEAN` (`failures = 0`)
- **Wilcoxon IEEE-754 tie-jitter audit:** `4` non-significant cases (`p in [0.496, 0.688]`) differ by `<= 0.03125` between `==` and `1e-12` tie-tolerance; `0` significance flips at `p <= 0.05`.
- **Locked Flags (all 24 `1.12` + `1.12:4` seed JSONs + both docs):** `public_beat_claim = false`, `is_general_model = false`, `future_peek = 0.0`, `y_test_scramble_gap = 0.0`, `zero_oracle_ast_violations = []`, `zero_mem_ppl_drift_pct = 0.0%`

## Combined `1.12:3 + 1.12:4` Promotion Assessment

- **Combined Status:** **`SYMBOLIC_PROMOTE_1_12_3__TEXT_MIXED_KEEP_1_11_TEXT`**
- **`1.12:3` Symbolic Stress Worlds:** **`PROMOTE_CANDIDATE`** (`Val`-selected `T4 + N7`: `Held-Test = 0.3206` vs `T0+K0 = 0.2488`, **`+0.0718`**, two-sided Wilcoxon `p = 0.00390625`, `min_slice_diff = +0.0094`, `is_true_O1 = True`, `patches_eliminated = 4`; Blind Seed `8`: `0.3053` vs `0.2815`, `+0.0237`).
- **`1.12:4` Real-Text `Qwen3-0.6B` Transfer (`T4+N7` vs `1.11:2` `IMMv2-Hybrid`):**
  - `P1 text_acc`: `0.1494 ± 0.0433` (`diff = -0.0150`, `p = 0.49609`)
  - `P2 text_acc`: `0.1388 ± 0.0193` (`diff = -0.0081`, `p = 0.64062`)
  - `P2 nll`: `2.0920 ± 0.0109` (`diff = -0.0133`, `p = 0.00977`)
  - `P3 held_acc`: `0.6099 ± 0.0335` (`diff = -0.0506`, `p = 0.00781`)
  - `P3 mdl_auroc`: `0.5385 ± 0.0373` (`diff = +0.0403`, `p = 0.04883`)
  - `ZeroMem / GenChat PPL Drift%`: `0.0000%` / `0.0000%`

Full machine-readable audit: [verify_v1_12_2_postpool.json](file:///home/mrpoink/Projects/CPA/public/data/verify_v1_12_2_postpool.json)
