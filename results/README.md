# IMM Experimental Results Dataset

Tidy, public-ready CSV tables deterministically harvested from verified JSON experiment artifacts in `docs/` and `public/data/` across campaigns `v1.02_repaired` through `v1.36:0` (`v1.34:0` Stage-0 only, strictly excluding aborted `v1.34` Stage-1 `micro_pool_*`).

All tables adhere to strict anti-leak and honesty conventions (`is_general_model = FALSE`, `public_beat_claim = FALSE`), use literal uppercase `NA` for missing values, `TRUE` / `FALSE` / `NA` for booleans, pure numeric values without unit suffixes or `±` formatting, and strictly repo-relative `source_path` provenance.

## Dataset Overview

| File | Dimensions | Granularity |
| --- | --- | --- |
| `results/imm_summary_metrics.csv` | `2054 × 29` | Condition / model-variant pooled summary metrics |
| `results/imm_seed_runs.csv` | `14436 × 22` | Per-seed run distributions (including repeat & smoke seeds) |
| `results/imm_kernel_telemetry.csv` | `706 × 25` | CUDA kernel timing, scaling, memory, and parity telemetry |
| `results/imm_training_dynamics.csv` | `220 × 55` | `v1.27:0`–`v1.36:0` epoch-by-epoch pathway RMS, Fire-Marshal occupancy/VIP, Standing-Room Bar Sink, pointer, coupling, and gradient dynamics |
| `results/imm_failure_forensics.csv` | `172 × 59` | `v1.27:0`–`v1.36:0` Stage-0 probe verdicts, corpus-vs-trace slot health, Fire-Marshal backpressure, Standing-Room Bar Sink, and 3-bucket error taxonomy |

---

## Data Dictionary

### 1. `results/imm_summary_metrics.csv` (`2054 × 29`)

| Column | Type / Units | Description |
| --- | --- | --- |
| `stage` | string | Pipeline stage identifier (e.g., `stage10a`, `v1_21_snap`, `v1_25_homotopy`) |
| `campaign_version` | string | Campaign version tag (e.g., `v1.11:1`–`v1.36:0`, `v1.02_repaired`–`v1.08_repaired`) |
| `benchmark` | string | Benchmark suite / tier (e.g., `core_4slice`, `statebench`, `babilong`, `babilong_1A_S_250k`) |
| `split` | string | Evaluation split or horizon slice (e.g., `test_composite`, `test_1x`, `0k`, `32k`, `T_2048`) |
| `model_variant` | string | Model arm or baseline name |
| `architecture_family` | string | Normalized family (`IMM`, `GatedDeltaNet`, `CausalTF`, `TTT`, `Qwen3_IMM`, `Qwen3_GDN`, `Qwen3_Baseline`, `ZeroParam`, `Oracle`, `Other`) |
| `is_imm` | boolean | `TRUE` for IMM variants, `FALSE` for baselines/rivals |
| `gate_status` | string | Standing ledger verdict (`PASS`, `FAIL`, `PARTIAL`, `SURVIVE`, `FALSIFIED`, `VOID`, `VERIFIED`) |
| `n_seeds` | integer | Number of pooled main evaluation seeds |
| `active_params` | integer (count) | Non-embedding / trainable active parameters |
| `total_params` | integer (count) | Total model parameters |
| `embedding_params` | integer (count) | Token/entity embedding parameters |
| `o1_state_bytes` | integer (bytes) | Constant O(1) recurrent state footprint in bytes |
| `primary_score` | float (proportion `[0, 1]`) | Primary accuracy / exact match / filtered top-1 metric mean |
| `primary_score_sd` | float (proportion) | Sample standard deviation (`ddof=1`) of `primary_score` |
| `secondary_score` | float (proportion) | Secondary metric mean (e.g., validation composite, macro-F1, final-quarter acc, top-5) |
| `secondary_score_sd` | float (proportion) | Standard deviation of `secondary_score` |
| `nll_or_loss` | float (nats) | Uncalibrated negative log-likelihood or loss mean |
| `nll_or_loss_sd` | float (nats) | Standard deviation of `nll_or_loss` |
| `cal_nll` | float (nats) | Temperature-calibrated NLL mean |
| `cal_nll_sd` | float (nats) | Standard deviation of `cal_nll` |
| `ece_15` | float (proportion) | 15-bin Expected Calibration Error |
| `beta_diff` | float (unitless) | Mean routing gate separation (`mean_beta_fact - mean_beta_distractor`) |
| `beta_diff_sd` | float (unitless) | Standard deviation of `beta_diff` |
| `auroc` | float (proportion `[0, 1]`) | Area Under ROC Curve (e.g., MDL / pre-failure hazard) |
| `latency_ms` | float (ms) | Mean query / step latency in milliseconds |
| `memory_mb` | float (MiB) | Peak GPU VRAM in MiB |
| `p_value_wilcoxon` | float (`[0, 1]`) | Two-sided paired Wilcoxon signed-rank p-value vs reference arm |
| `source_path` | string | Canonical repo-relative JSON path |

### 2. `results/imm_seed_runs.csv` (`14436 × 22`)

| Column | Type / Units | Description |
| --- | --- | --- |
| `seed` | integer | Random seed (`51`–`60` main pool, `8` blind seed, `209` smoke seed) |
| `is_repeat` | boolean | `TRUE` for deterministic repeat verification runs |
| `stage` | string | Stage directory or suite identifier |
| `campaign_version` | string | Campaign version tag |
| `benchmark` | string | Benchmark name |
| `split` | string | Split / slice identifier |
| `model_variant` | string | Model arm or baseline name |
| `architecture_family` | string | Normalized architecture family |
| `is_imm` | boolean | `TRUE` for IMM variants, `FALSE` otherwise |
| `block_size` | integer (tokens) | Chunk/block size if recorded |
| `active_params` | integer (count) | Non-embedding / active parameter count |
| `o1_state_bytes` | integer (bytes) | O(1) recurrent state bytes |
| `accuracy` | float (proportion `[0, 1]`) | Per-seed accuracy / recall / top-1 score |
| `nll_or_loss` | float (nats) | Per-seed uncalibrated NLL / loss |
| `cal_nll` | float (nats) | Per-seed temperature-calibrated NLL |
| `ece_15` | float (proportion) | Per-seed 15-bin ECE |
| `beta_fact` | float (unitless) | Mean `beta` on fact blocks |
| `beta_distractor` | float (unitless) | Mean `beta` on distractor blocks |
| `beta_diff` | float (unitless) | Per-seed `beta_fact - beta_distractor` |
| `latency_ms` | float (ms) | Per-seed query / step latency in milliseconds |
| `memory_mb` | float (MiB) | Peak GPU VRAM in MiB |
| `source_path` | string | Canonical repo-relative JSON path |

### 3. `results/imm_kernel_telemetry.csv` (`706 × 25`)

| Column | Type / Units | Description |
| --- | --- | --- |
| `campaign_version` | string | Campaign version tag (`v1.16_kernels` through `v1.36:0`) |
| `kernel_name` | string | Kernel benchmark / parity test case identifier |
| `model_variant` | string | Kernel / model variant name |
| `tier` | string | Parameter scale tier (`Core_88k`, `S_250k`, `M_1M`, `L_4M`, `XL_10M`, or `NA`) |
| `device_label` | string | Normalized GPU hardware label (`RTX_3060`, `RTX_5070`) |
| `compute_cap` | string | CUDA compute capability (e.g., `8.6`, `12.0`) |
| `precision_mode` | string | Arithmetic precision (`fp32`) |
| `block_size` | integer (tokens) | Block size `C` |
| `batch_size` | integer (sequences) | Batch size `B` |
| `seq_len_tokens` | integer (tokens) | Sequence length `T` in tokens |
| `n_blocks` | integer (blocks) | Number of blocks `L_blk` |
| `h_cab` | integer (heads) | Number of cabinet heads `H_cab` |
| `l_cab` | integer (layers) | Number of cabinet layers `L_cab` |
| `active_params` | integer (count) | Non-embedding active parameter count |
| `o1_state_bytes` | integer (bytes) | O(1) recurrent state bytes |
| `latency_ms` | float (ms) | Forward/backward/query execution latency in milliseconds |
| `speedup_vs_baseline` | float (ratio `x`) | Speedup multiplier relative to eager / reference baseline |
| `memory_mb` | float (MiB) | Peak GPU VRAM in MiB |
| `bwd_smem_bytes` | integer (bytes) | Backward kernel shared memory allocation in bytes |
| `max_fwd_diff` | float (abs error) | Maximum absolute forward output difference vs reference |
| `max_rel_grad_err` | float (rel error) | Maximum relative gradient error vs reference |
| `min_cos` | float (cosine sim) | Minimum gradient cosine similarity vs reference |
| `repeat_diff` | float (abs error) | Deterministic repeat run max absolute difference |
| `parity_pass` | boolean | `TRUE` if parity / determinism gate passed |
| `source_path` | string | Canonical repo-relative JSON path |

### 4. `results/imm_training_dynamics.csv` (`220 × 55`)

| Column | Type / Units | Description |
| --- | --- | --- |
| `campaign_version` | string | Campaign version tag (`v1.27:0`, `v1.28:0`, `v1.29:0`, `v1.30:0`, `v1.31:0`, `v1.32:0`, `v1.33:0`, `v1.34:0`, `v1.35:0`, `v1.36:0`) |
| `regime` | string | Evaluation regime (`statebench_core`, `babilong`) |
| `benchmark` | string | Benchmark identifier |
| `tier` | string | Parameter scale tier (`Core_88k`, `S_250k`) |
| `seed` | integer | Diagnostic seed (`209`) |
| `model_variant` | string | Model variant (`IMM-v127-Core`, `IMM-v127`, `IMM-v128-Core`, `IMM-v128`, `IMM-v129-Core`, `IMM-v129`, `IMM-v130-Core`, `IMM-v130`, `IMM-DualSpeed-Core`, `IMM-DualSpeed`, `IMM-Standard-Core`, `IMM-Standard`) |
| `epoch` | integer | Training milestone epoch (`0, 1, 2, 5, 10, 15, 18` / `20` / `22` / `24`, or `11`) |
| `is_final_epoch` | boolean | `TRUE` on the final recorded epoch |
| `train_loss` | float (nats) | Epoch training loss |
| `val_loss` | float (nats) | Epoch validation loss |
| `val_acc` | float (proportion `[0, 1]`) | Epoch validation accuracy (`val_composite` / `val_short`) |
| `val_0k_acc` | float (proportion `[0, 1]`) | `0k` validation accuracy (BABILong only; `NA` for Core) |
| `val_s1` | float (proportion `[0, 1]`) | `v1.28:0` & `v1.29:0` `Core_88k` slice `S1` validation accuracy (`NA` for `v1.27:0` or BABILong) |
| `val_s2` | float (proportion `[0, 1]`) | `v1.28:0` & `v1.29:0` `Core_88k` slice `S2` validation accuracy (`NA` for `v1.27:0` or BABILong) |
| `val_s3` | float (proportion `[0, 1]`) | `v1.28:0` & `v1.29:0` `Core_88k` slice `S3` validation accuracy (`NA` for `v1.27:0` or BABILong) |
| `val_s4` | float (proportion `[0, 1]`) | `v1.28:0` & `v1.29:0` `Core_88k` slice `S4` validation accuracy (`NA` for `v1.27:0` or BABILong) |
| `corpus_dead_slots_frac` | float (`[0, 1]`) | `v1.29:0` corpus-wide fraction of KV slots with `< 1%` write share (`NA` for prior versions) |
| `per_trace_active_slots_mean` | float (`[0, 1]`) | `v1.29:0` mean per-trace fraction of active slots (`>= 0.05` write mass; `NA` for prior versions) |
| `a_fact_mean` | float (unitless) | Mean master write gate `a_t` on fact/observation blocks |
| `a_distractor_mean` | float (unitless) | Mean master write gate `a_t` on distractor/silent blocks |
| `a_diff` | float (unitless) | `a_fact_mean - a_distractor_mean` |
| `w_kv_mean` | float (unitless) | Mean KV write gate `w_kv` (`v1.27:0`; `NA` for `v1.28:0`+) |
| `gamma_rot_mean` | float (unitless) | Mean Cayley rotation gate `gamma_rot` |
| `pointer_step_rad_mean` | float (radians) | `v1.28:0`+ mean phase-pointer rotation step in radians (`NA` for `v1.27:0`) |
| `rho_ptr_mean` | float (unitless) | `v1.28:0`+ mean phase-pointer radial gate `rho_ptr` (`NA` for `v1.27:0`) |
| `kappa_ptr_mean` | float (unitless) | `v1.28:0`+ mean phase-pointer concentration `kappa_ptr` (`NA` for `v1.27:0`) |
| `occ_total_mean` | float (slots) | `v1.29:0` mean total Fire-Marshal occupancy sum across slots (`NA` for prior versions) |
| `occ_max_slot_mean` | float (occupancy) | `v1.29:0` mean maximum single-slot occupancy (`NA` for prior versions) |
| `c_marshal_mean` | float (slots) | `v1.29:0` mean Fire-Marshal capacity threshold `C_marshal` (`NA` for prior versions) |
| `kappa_marshal_mean` | float (unitless) | `v1.29:0` mean Fire-Marshal backpressure slope `kappa_marshal` (`NA` for prior versions) |
| `gamma_vip_mean` | float (unitless) | `v1.29:0` mean VIP occupancy repulsion strength `gamma_vip` (`NA` for prior versions) |
| `b_open_mean` | float (logits) | `v1.29:0` mean Fire-Marshal open-door bias `b_open` (`NA` for prior versions) |
| `backpressure_p_mean` | float (logits) | `v1.29:0` mean Fire-Marshal door backpressure `p_prev` (`NA` for prior versions) |
| `vip_score_fact_mean` | float (`[0, 1]`) | `v1.29:0`+ mean VIP score `sigmoid(z_vip)` on fact blocks (`NA` for prior versions) |
| `vip_score_distractor_mean` | float (`[0, 1]`) | `v1.29:0`+ mean VIP score `sigmoid(z_vip)` on distractor blocks (`NA` for prior versions) |
| `eta_vip_mean` | float (unitless) | `v1.30:0` mean VIP booth attraction strength `eta_vip` (`NA` for prior versions) |
| `b_bar_mean` | float (logits) | `v1.30:0` mean 9th standing-room bar-sink logit `b_bar` (`NA` for prior versions) |
| `bar_sink_share_fact_mean` | float (`[0, 1]`) | `v1.30:0` mean standing-room bar-sink routing share `r_bar` on fact blocks (`NA` for prior versions) |
| `bar_sink_share_distractor_mean` | float (`[0, 1]`) | `v1.30:0` mean standing-room bar-sink routing share `r_bar` on distractor blocks (`NA` for prior versions) |
| `turnover_delta_mean` | float (`[0, 0.35]`) | `v1.29:0`+ mean Fire-Marshal occupancy turnover rate `delta_turn` (`NA` for prior versions) |
| `kv_to_lie_coupling_rms` | float (unitless) | `v1.28:0`+ RMS of serial `W_kv2lie * v_kv_seq` coupling into Lie pathway (`NA` for `v1.27:0`) |
| `rms_lie_out` | float (unitless) | RMS norm of Lie pathway output projection |
| `rms_kv_out` | float (unitless) | RMS norm of KV pathway output projection |
| `lie_to_kv_rms_ratio` | float (ratio) | `rms_lie_out / rms_kv_out` |
| `alpha_kv_mean` | float (unitless) | Mean `softplus(alpha_kv_raw)` scaling factor (`v1.27:0`; `NA` for `v1.28:0`+) |
| `min_eig_lambda` | float (unitless) | Minimum eigenvalue of IEKF precision matrix `Lambda_T` |
| `grad_rms_lie_monoid` | float (RMS) | Gradient RMS across Lie monoid parameters |
| `grad_rms_iekf_theta_q` | float (RMS) | Gradient RMS on IEKF `theta_q` |
| `grad_rms_kv_wk` | float (RMS) | Gradient RMS on KV key projection `kv_wk` |
| `grad_rms_kv_wv` | float (RMS) | Gradient RMS on KV value projection `kv_wv` |
| `grad_rms_gate_a` | float (RMS) | Gradient RMS across master gate `w_a_shared / w_a_head / b_a_head` |
| `grad_rms_kv2lie` | float (RMS) | `v1.28:0`+ gradient RMS on serial coupling `W_kv2lie` (`NA` for `v1.27:0`) |
| `grad_rms_marshal_vip` | float (RMS) | `v1.29:0` gradient RMS across Fire-Marshal & VIP parameters (`NA` for prior versions) |
| `lie_to_kv_wk_grad_ratio` | float (ratio) | `grad_rms_lie_monoid / grad_rms_kv_wk` |
| `source_path` | string | Canonical repo-relative JSON path |

### 5. `results/imm_failure_forensics.csv` (`172 × 59`)

| Column | Type / Units | Description |
| --- | --- | --- |
| `campaign_version` | string | Campaign version tag (`v1.27:0`, `v1.28:0`, `v1.29:0`, `v1.30:0`, `v1.31:0`, `v1.32:0`, `v1.33:0`, `v1.34:0`, `v1.35:0`, `v1.36:0`) |
| `revision` | string | Stage-0 revision identifier (`rev_0`, `rev_1`, `rev_2`) |
| `probe_id` | string | Stage-0 probe or sub-probe identifier (`1A`..`5b`) |
| `regime` | string | Diagnostic regime or test task |
| `tier` | string | Parameter scale tier |
| `model_variant` | string | Model or kernel variant |
| `device_label` | string | Normalized GPU hardware label (`RTX_3060`, `RTX_5070`, `NA`) |
| `gate_passed` | boolean | `TRUE` if pre-registered Stage-0 gate passed, `FALSE` otherwise |
| `funnel_decision` | string | Stage-0 funnel decision (`STAGE0_HARD_STOP`) |
| `metric_name` | string | Primary audited gate metric name |
| `metric_value` | float | Measured primary gate metric value |
| `gate_threshold` | float | Pre-registered Stage-0 threshold |
| `primary_failure_mode` | string | Categorized failure mode (`NONE` if passed) |
| `write_slot_entropy_norm` | float (`[0, 1]`) | Normalized Shannon entropy of KV slot write distribution |
| `read_slot_entropy_norm` | float (`[0, 1]`) | Normalized Shannon entropy of KV slot read distribution |
| `max_slot_write_share` | float (`[0, 1]`) | Maximum single-slot share of KV writes |
| `corpus_dead_slots_frac` | float (`[0, 1]`) | `v1.29:0` corpus-wide fraction of KV slots with `< 1%` write share |
| `dead_slots_frac` | float (`[0, 1]`) | Fraction of KV slots with `< 1%` write share |
| `per_trace_active_slots_mean` | float (`[0, 1]`) | `v1.29:0` mean per-trace fraction of active slots (`>= 0.05` write mass) |
| `key_offdiag_cos_rms` | float (`[0, 1]`) | Off-diagonal RMS cosine similarity of `K_mem_T` slot keys |
| `n_total` | integer | Total evaluated validation examples (where recorded) |
| `n_errors` | integer | Total validation errors at closeout |
| `err_recency_trap_frac` | float (`[0, 1]`) | Fraction of errors matching last-mention / recency prediction |
| `err_majority_collapse_frac` | float (`[0, 1]`) | Fraction of errors matching majority class |
| `err_write_retention_miss_frac` | float (`[0, 1]`) | `v1.27:0` fraction of errors where fact key cosine `< 0.50` in `K_mem_T` |
| `err_read_composition_miss_frac` | float (`[0, 1]`) | `v1.27:0` fraction of errors where fact key cosine `>= 0.50` yet prediction missed |
| `err_unwritten_or_evicted_frac` | float (`[0, 1]`) | `v1.28:0`+ 3-bucket fraction of errors where fact key cosine `< 0.50` in `K_mem_T` |
| `err_slot_collision_smear_frac` | float (`[0, 1]`) | `v1.28:0`+ 3-bucket fraction of errors with retained fact key (`cos >= 0.50`) plus same-slot collision or distractor smear |
| `err_isolated_readout_miss_frac` | float (`[0, 1]`) | `v1.28:0`+ 3-bucket fraction of errors with retained fact key and zero collision/smear yet readout missed |
| `a_fact_mean` | float | Final mean master gate on fact/observation blocks |
| `a_distractor_mean` | float | Final mean master gate on distractor/silent blocks |
| `a_diff` | float | `a_fact_mean - a_distractor_mean` |
| `w_kv_mean` | float | Final mean KV write gate (`v1.27:0`; `NA` for `v1.28:0`+) |
| `gamma_rot_mean` | float | Final mean Cayley rotation gate |
| `pointer_step_rad_mean` | float (radians) | `v1.28:0`+ final mean phase-pointer rotation step in radians |
| `rho_ptr_mean` | float | `v1.28:0`+ final mean phase-pointer radial gate `rho_ptr` |
| `kappa_ptr_mean` | float | `v1.28:0`+ final mean phase-pointer concentration `kappa_ptr` |
| `occ_total_mean` | float (slots) | `v1.29:0` final mean total Fire-Marshal occupancy sum |
| `occ_max_slot_mean` | float (occupancy) | `v1.29:0` final mean maximum single-slot occupancy |
| `c_marshal_mean` | float (slots) | `v1.29:0` final mean Fire-Marshal capacity threshold `C_marshal` |
| `kappa_marshal_mean` | float | `v1.29:0` final mean Fire-Marshal backpressure slope `kappa_marshal` |
| `gamma_vip_mean` | float | `v1.29:0` final mean VIP occupancy repulsion strength `gamma_vip` |
| `b_open_mean` | float (logits) | `v1.29:0` final mean Fire-Marshal open-door bias `b_open` |
| `backpressure_p_mean` | float (logits) | `v1.29:0` final mean Fire-Marshal door backpressure `p_prev` |
| `vip_score_fact_mean` | float (`[0, 1]`) | `v1.29:0`+ final mean VIP score on fact blocks |
| `vip_score_distractor_mean` | float (`[0, 1]`) | `v1.29:0`+ final mean VIP score on distractor blocks |
| `eta_vip_mean` | float (unitless) | `v1.30:0` final mean VIP booth attraction strength `eta_vip` |
| `b_bar_mean` | float (logits) | `v1.30:0` final mean 9th standing-room bar-sink logit `b_bar` |
| `bar_sink_share_fact_mean` | float (`[0, 1]`) | `v1.30:0` final mean standing-room bar-sink routing share `r_bar` on fact blocks |
| `bar_sink_share_distractor_mean` | float (`[0, 1]`) | `v1.30:0` final mean standing-room bar-sink routing share `r_bar` on distractor blocks |
| `turnover_delta_mean` | float (`[0, 0.35]`) | `v1.29:0`+ final mean occupancy turnover rate `delta_turn` |
| `kv_to_lie_coupling_rms` | float | `v1.28:0`+ final RMS of serial `W_kv2lie * v_kv_seq` coupling |
| `rms_lie_out` | float | Final Lie output RMS norm |
| `rms_kv_out` | float | Final KV output RMS norm |
| `lie_to_kv_rms_ratio` | float | Final `rms_lie_out / rms_kv_out` |
| `alpha_kv_mean` | float | Final `softplus(alpha_kv_raw)` mean (`v1.27:0`; `NA` for `v1.28:0`+) |
| `min_eig_lambda` | float | Final minimum eigenvalue of `Lambda_T` |
| `wall_clock_s` | float (seconds) | Measured probe / revision GPU wall time |
| `source_path` | string | Canonical repo-relative JSON path |

---

## Rebuilding & Loading

Rebuild all five CSV tables deterministically using Python 3 standard library only:

```bash
python3 results/build_results.py
```

Load cleanly in R with explicit `NA` handling:

```r
library(readr)

summary_df   <- read_csv("results/imm_summary_metrics.csv", na = "NA")
seed_df      <- read_csv("results/imm_seed_runs.csv", na = "NA")
kernel_df    <- read_csv("results/imm_kernel_telemetry.csv", na = "NA")
dynamics_df  <- read_csv("results/imm_training_dynamics.csv", na = "NA")
forensics_df <- read_csv("results/imm_failure_forensics.csv", na = "NA")
```
