# Stage 8b Non-Stationary Regime Flip (`T=36`) + 160-Clause MDL Haystack + `<IT>` Pronoun Router Preregister

- **Locked `gate_hash` (`python/imm_stage8b_drift_haystack/gates.json`):** `e014053e6ecce35ba258edb5c840c63fd4eafa44d716ed3400f2c7bdf5a2dba0`
- **Locked `world_sha` (`python/imm_latent_physics_world/world.py`):** `31af4fa327d32d9afdec445b462779f7e9f61b1f8e12fb9fe8bcf0ecdf3a888e`
- **Branch / Package:** `cursor/stage8b-drift-haystack-routing` (`python/imm_stage8b_drift_haystack/`), cut from `origin/cursor/stage4d-sequential-rivals-bayescal`.
- **Flags:** `public_beat_claim = false`, `is_general_model = false`.

## Locked Architecture, Extrapolation & Training Schedule
- **Core Parameter Band (`non_emb` in `[81,500, 90,000]`, target `~85,800`):**
  - `8b-GatedDeltaNet`: `non_emb = 85,784` (`emb = 7,552`, `total = 93,336`). Position-free `emb(V, 64)` + clause `Trunk(ff=128)` (no fixed `12`-step `cpos`) + 2 causal multi-head Gated DeltaNet blocks (`D_MODEL=64, N_HEAD=4, D_HEAD=16, FF_DN=71`) + `Linear(64, 8)`.
  - `8b-TTT-Linear`: `non_emb = 85,904` (`emb = 7,552`, `total = 93,456`). Position-free `emb(V, 64)` + clause `Trunk(ff=128)` (no fixed `12`-step `cpos`) + 2 causal multi-head TTT-Linear blocks (`D_MODEL=64, N_HEAD=4, D_HEAD=16, FF_TTT=64`, pure-tensor causal LayerNorm-Linear MSE inner updates under both `train()` and `eval()`) + `Linear(64, 8)`.
  - `8b-IMM-ObsFiltered`: `non_emb = 85,872` (`emb = 8,576`, `entity_bank = 384`, `total = 94,832`). Exact Stage 4a `AffineStableRLSModel(arm="obs_filtered")`, trained once on `T=6` `Seen` trajectories and kept frozen across all 3 protocols and update regimes.
- **Training Schedule (Strictly `T=6` `Seen` Trajectories, `4800 x 6`):**
  - Sequential rivals (`8b-GatedDeltaNet`, `8b-TTT-Linear`): `epochs = 80`, `batch_size = 64`, `lr = 0.003` cosine to `0.0003`, `AdamW(weight_decay=0.001)`, `mask_prob = 0.5`.
  - `8b-IMM-ObsFiltered`: `epochs = 50`, `batch_size = 64`, `lr = 0.003` cosine to `0.0003`, `beta_sc = 0.5`, `beta_b = 0.2`, `beta_m_reg = 0.001`, `beta_obs = 1.0`.
  - Validation-only calibration (zero test splits touched): `gamma in [0.01, 0.1, 0.5, 1.0, 5.0]` and `kappa in [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]` on `val_seen + val_noise`; readout-subspace (`P_out in R^{8 x 32}`) noise scale `sigma2_8` on stationary `val_seen p2`.

## Locked Diagnostic Protocols
1. **Protocol 1 — Non-Stationary Regime Flip (`T=36`, flip 2 latent traits at `t=18`):**
   - Evaluates `8b-GatedDeltaNet`, `8b-TTT-Linear`, `RLS-Static`, `RLS-FixedForget` (`val_seen`-tuned `gamma_forget in [0.7, 0.8, 0.85, 0.9, 0.95]`), and `RLS-SurpriseForget` (closed-form Bonferroni union-bound over `T=36` at `alpha=0.05`: readout-subspace Mahalanobis `Chi2_8(1 - alpha/72)` and `E_obs` BayesCal NLL `log(8*36/(alpha/2))`, resetting `G, u` via `gamma_min = 0.0` upon surprise spike) on `Seen` (`96` streams) and `Unseen` (`128` `Held-SeenCombo` streams), logging `pre_flip` (`t=0..17`), `post_flip_all` (`t=18..35`), `post_flip_settled` (`t=24..35`), and paired Wilcoxon tests.
2. **Protocol 2 — 160-Clause MDL Haystack (`T_stream=160`, `needle_len=8`):**
   - `64` `Unseen` (`Held-SeenCombo`) `160`-clause streams (`32` pure-clean, `32` with an injected `8`-clause novel-concept needle) plus `6`-clause clean follow-up query.
   - Compares `Naive-Stage4a-Manager` (unadjusted single-test `alpha=0.05` unscaled residual `Chi2_8(0.95)`) vs `Bonferroni-Mahalanobis-Manager` (covariance-scaled readout-subspace Mahalanobis + `E_obs` BayesCal MDL bound with closed-form Bonferroni `alpha=0.05 / 160` correction) under identical symmetric quarantine updates on `precision`, `recall`, `f1`, `false_alarms_per_160`, `auroc`, `clean_stream_unfragmented_rate`, and clean entity recovery (`clean_followup_all`, `clean_transition_retention`, `trait_episode_bit_acc`, `trait_episode_combo_acc`).
3. **Protocol 3 — `<IT>` Pronoun Coreference Router (`T=32`, `128` `Unseen` entity pairs):**
   - `Seg1(A, 6)` + `Seg2(B, 6)` + `Seg3(Distractor, 2)` + `Seg4(<IT>, 6)` + `Seg5(Distractor Follow-up, 6)` + `Seg6(Referent Follow-up, 6)`.
   - Evaluates `8b-GatedDeltaNet`, `8b-TTT-Linear`, `RLS-NoRouter`, `RLS-RecencyHeuristic`, and `RLS-E_obs-<IT>-Router` (closed-form Bayesian posterior over candidate banks `{A, B}` using `E_obs` readout-subspace Mahalanobis likelihood, committing `<IT>` segment stats only to the inferred referent) on `<IT>` routing accuracy, `<IT>` segment Acc/NLL, distractor follow-up Acc/NLL, referent follow-up Acc/NLL, and overall Acc/NLL.

## Evaluation Pool & Seed `209` Plumbing Lock Check
- **Pool:** `10` pooled seeds `51..60` + blind seed `8` + repeat seed `51_repeat` (`repeat_tol = 1e-4`), `CUDA_VISIBLE_DEVICES=1` (`NVIDIA GeForce RTX 3060`), `ProcessPoolExecutor(max_workers=3, mp_context=spawn)`, `OMP/MKL/OPENBLAS/torch_threads=1`.
- **Plumbing Seed `209` Lock Check:**
  - `plumbing = ok`, `y_test_scramble_gap = 0.0`, `future_peek_t36_max = 0.0`, `peak_vram_mib = 524.83 MiB`, `wall_clock_s = 418.74 s`.
  - `Protocol 1 Unseen` (`Pre-Flip` / `Post-Flip All` / `Post-Flip Settled` Acc): `8b-GatedDeltaNet` (`0.4618 / 0.4201 / 0.4316`), `8b-TTT-Linear` (`0.4245 / 0.3147 / 0.3229`), `RLS-Static` (`0.8767 / 0.2999 / 0.3633`), `RLS-FixedForget` (`0.8572 / 0.7174 / 0.8763`), `RLS-SurpriseForget` (`0.8759 / 0.7713 / 0.8906`).
  - `Protocol 2`: `Naive` (`prec=0.3537, rec=0.8125, f1=0.4929, FA/160=5.8824, unfrag=0.0938`) vs `Bonferroni-Mahalanobis` (`prec=0.9935, rec=0.6016, f1=0.7494, FA/160=0.0327, unfrag=0.9688`).
  - `Protocol 3`: `it_routing_acc_final = 1.0000`, `it_t1_5 = 0.9531 / 0.2242`, `distractor_all = 0.9518 / 0.1674` vs `RecencyHeuristic` (`0.2141 / 4.3542`, `0.6823 / 0.9783`).
