# Stage 10 Independent Adversarial Peer-Review Verification (`Worker V`)

- **POST_POOL_AUDIT:** `VERIFIED_CLEAN` (`failures=0`)
- **PRE_POOL_AUDIT (Re-Run):** `PASS` (`violations=0`)
- **Global Max Recompute Error:** `1.776e-15` (threshold `<= 1.0e-12`)
- **Governance Flags (all 24 raw seeds, both `gates.json`, both `numbers.json`):** `public_beat_claim == false`, `is_general_model == false`

## 1. Stage 10a (`stage10a_wall1_comp_recon`) Post-Pool Audit

- **Raw Seeds Verified:** `51..60` (10 distinct), `51_repeat`, `8` (blind holdout, excluded from `51..60`), `pool_meta.json`
- **Max Recompute Error:** `0.000e+00`
- **Repeat Gap (`seed_51` vs `seed_51_repeat`):** `0.000e+00` (gate `<= 1.0e-4`)
- **Causality & Scramble (all 12 seeds):** `future_peek_max = 0.000e+00`, `y_test_scramble_gap = 0.000e+00`
- **Blind Seed 8 z-scores:** `proto_a_dis=+0.02`, `proto_b_ctx=-1.01`, `proto_b_bleed=-0.37`
- **`gates_passed`:** `False` (honest mixed outcome: mechanism & Wilcoxon superiority gates PASS; absolute `0.65` thresholds MISS)

## 2. Stage 10b (`stage10b_wall2_qwen_text`) Post-Pool Audit

- **Raw Seeds Verified:** `51..60` (10 distinct), `51_repeat`, `8` (blind holdout, excluded from `51..60`), `pool_meta.json`
- **Max Recompute Error:** `1.776e-15`
- **Repeat Gap (`seed_51` vs `seed_51_repeat`):** `0.000e+00` (gate `<= 1.0e-4`)
- **Zero-Oracle AST Violations (all 12 seeds):** `0`
- **Zero-Prefix CE Alignment Max Diff (all 12 seeds):** `0.022744`
- **Blind Seed 8 z-scores:** `b1_imm_held_acc=+2.93`, `b2_imm_sub_recall=-0.57`, `b2_imm_token_f1=+0.17`
- **`gates_passed`:** `False` (honest negative/mixed outcome: governance/repeat/parity/stale-intrusion PASS; B1 & B2 capability gates FAIL)

## 3. Artifacts

- Pre-pool script & JSON: `/home/mrpoink/Projects/CPA/python/verify_stage10_prepool.py`, `/home/mrpoink/Projects/CPA/public/data/verify_stage10_prepool.json`
- Post-pool script & JSON: `/home/mrpoink/Projects/CPA/python/verify_stage10_postpool.py`, `/home/mrpoink/Projects/CPA/public/data/verify_stage10_postpool.json`
