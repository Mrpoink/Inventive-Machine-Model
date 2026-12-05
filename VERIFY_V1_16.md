POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap_core = 0.0
repeat_gap_ext = 0.0

# VERIFY v1.16.2 — Worker V Independent Post-Pool Audit

`max_recompute_err = 0.0`: all `393` leaves of `docs/v1.16-core-numbers.json` (including `ddof=1` sample SD `*_std` and `promotion_gate.min_slice_diff_4slice`) reproduce directly from the raw `seed_*.json` files with `max_abs_err = 0.0` and `max_sd_err_vs_ddof1 = 0.0`.

## Check-by-check

| # | Check | Status | Detail |
|---|---|---|---|
| 0 | Seed labels, phase tags, per-seed distinctness | **PASS** | label_issues=none; duplicate_payload_pairs=none; core GPU=['NVIDIA GeForce RTX 5070']; ext GPU=['NVIDIA GeForce RTX 3060'] |
| 1a | Field-by-field recompute of docs/v1.16-core-numbers.json (all leaves; ddof=1 SD + min_slice_diff_4slice) | **PASS** | 393 leaves compared; max_abs_err=0.0 at ''; structural/non-numeric issues=none; composite-from-slices max err=0.000e+00 |
| 1b | SD convention: builder *_std == sample SD (ddof=1) per protocol | **PASS** | builder *_std == np.std(ddof=1) exactly (max_abs_err=0.0e+00); min_slice_diff_4slice=-0.019791666666666666 matches -0.019791666666666666 |
| 1c | Exact Wilcoxon p: stats_utils vs independent enumeration | **PASS** | stats_utils p=0.921875, own p=0.921875, builder p=0.921875 |
| 1d | min_slice_diff slice sets (10-slice and 4-slice rule) match | **PASS** | 10-slice=-0.080729 (S3_hop8, builder=-0.080729); 4-slice rule=-0.019792 (S4_query, builder=-0.019792) |
| 2a | Core repeat gap seed_51 vs seed_51_repeat == 0.0 (strict, union of keys, strings/bools/list-lengths) | **PASS** | max_abs=0.0 at ''; issues=none; excluded keys=['ms_per_step', 'peak_vram_mib', 'repeat', 'v112_ckpt_path', 'v116_ckpt_path', 'wall_clock_s'] |
| 2b | Ext repeat gap seed_51_ext vs seed_51_ext_repeat == 0.0 (strict) | **PASS** | max_abs=0.0 at ''; issues=none |
| 2c | Blind seed_8 separation (not in 51..60, not a copy, excluded from means) | **PASS** | 8 in pool seeds=False; min max-abs-diff core seed_8 vs 51..60=15344029.6650; ext=0.2868; repeat vs seeds 52..60 min diff=14432376.6232 (repeat is not a copy of another seed); 10-seed means reproduce builder exactly with seed_8 excluded |
| 3a | Promotion verdict KEEP_G0_CONTROL correct under rule (4-slice) | **PASS** | G*=G3; mean diff=-0.006857 (beats G0: False); p=0.921875 (<=0.05: False); min4=-0.019792 (>=-0.005: False); all three fail -> KEEP_G0_CONTROL |
| 3b | G* chosen from Val only (data + AST) | **PASS** | val-argmax=G3 (val 0.340433); test-argmax=G4 (test 0.334031) != G* -> selection not test-driven; AST issues=none; per-seed winner issues=none |
| 4a | gate_hash == sha256(gates.json) on 12/12 core + builder numbers; ext schema parameters match gates.json | **PASS** | sha256(gates.json)=abf167705a489eb3246f9c5ffddbf1b199df1375ab7c6a83a5cb2a3acea636bb; core matching gate_hash=12/12; mismatched=none; builder numbers match=True; ext stage/s5_budgets/t_sweep/h_sweep match=12/12 (mismatches=none), ext_repeat_gap=0.0 (note: eval_s5_and_2048.py schema omits top-level gate_hash on ext JSONs) |
| 4b | public_beat_claim == false and is_general_model == false everywhere | **PASS** | checked 24 pool + 2 smoke JSONs + builder numbers + gates.json; violations=none |
| 4c | Baseline SHA-256 manifest unchanged | **PASS** | 73/73 unchanged; problems=none |
| 4d | future_peek/scramble/byte_diff/nan_inf/unsolved_leak (24/24) + g0_n7_parity_diff (12/12 core) at required exact values | **PASS** | value violations=none; occurrences per field (core/ext)={'future_peek_max': {'core': 12, 'ext': 12}, 'y_test_scramble_gap': {'core': 12, 'ext': 12}, 'byte_diff': {'core': 84, 'ext': 84}, 'nan_inf_count': {'core': 84, 'ext': 756}, 'unsolved_cabinet_attn_leak_frac': {'core': 84, 'ext': 756}, 'g0_n7_parity_diff': {'core': 12, 'ext': 0}}; ABSENT required fields=none (g0_n7_parity_diff is core S1..S4 only, N/A to ext) |
| 5 | verify_v1_16_1_prepool.py re-run: 0 violations | **PASS** | re-ran now, exit=0; device=cuda:0; verdict=PASS; violations=0; laws passed=11/11 |
| 6 | Raw seed JSONs unchanged during audit | **PASS** | sha256 before == after for 26 files |

## Promotion verdict (recomputed from raw seed JSONs)

| Arm | Val mean | Val SD (ddof=1) | Test mean | Test SD (ddof=1) | Test SD builder (ddof=1) |
|---|---:|---:|---:|---:|---:|
| G0 | 0.302854 | 0.032624 | 0.320599 | 0.031621 | 0.031621 |
| G1 | 0.276614 | 0.033615 | 0.267402 | 0.020130 | 0.020130 |
| G2 | 0.307006 | 0.025678 | 0.309077 | 0.023726 | 0.023726 |
| G3 (G*) | 0.340433 | 0.026933 | 0.313742 | 0.021711 | 0.021711 |
| G4 | 0.326918 | 0.021275 | 0.334031 | 0.027108 | 0.027108 |
| G5 | 0.318559 | 0.018284 | 0.301081 | 0.021184 | 0.021184 |
| G6 | 0.311722 | 0.026780 | 0.299176 | 0.024315 | 0.024315 |

- Val-selected G* = **G3** (test argmax would be G4; selection is not test-driven).
- Held-test G* − G0: mean **-0.006857**, SD(ddof=1) 0.028729, +6/−4, exact two-sided Wilcoxon **p = 0.921875** (independent impl: 0.921875).
- min_slice_diff, 4-slice rule set ['S1_all', 'S2_all', 'S3_ctx', 'S4_query']: **-0.019792** (S4_query).
- min_slice_diff, 10-slice set: **-0.080729** (S3_hop8).
- Blind seed 8 (G* − G0): +0.009509 (not in pool; not used for selection or verdict).
- Rule: beats G0 = False; p ≤ 0.05 = False; min4 ≥ −0.005 = False → **KEEP_G0_CONTROL** (builder: KEEP_G0_CONTROL).

| Slice | G* − G0 |
|---|---:|
| S1_all (rule) | +0.012664 |
| S1_post_flip | +0.034755 |
| S1_it_probe | +0.061660 |
| S2_all (rule) | -0.001813 |
| S2_abelian | +0.002018 |
| S2_swap_shift | +0.004131 |
| S2_irrev | -0.010393 |
| S3_ctx (rule) | -0.018490 |
| S3_hop8 | -0.080729 |
| S4_query (rule) | -0.019792 |

## Honesty flags

- `public_beat_claim = false`, `is_general_model = false` in all 24 pool JSONs, both smoke JSONs, builder numbers, and gates.json.
- No arm is promoted. G0 (T4+N7 control) stays.
- Every number in this file and in `atlas_inputs` was recomputed by Worker V from the raw `seed_*.json` files. No builder file was edited.

## Schema notes
- ext JSON schema (eval_s5_and_2048.py) omits top-level gate_hash and g0_n7_parity_diff (core S1..S4 only); ext parameters (stage, s5_budgets, t_sweep, h_sweep) match gates.json on 12/12 files with ext_repeat_gap == 0.0

Machine-readable report with `atlas_inputs`: `/home/mrpoink/Projects/CPA/public/data/verify_v1_16_2_postpool.json`
