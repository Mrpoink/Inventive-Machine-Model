# IMM v1.39 Phase 3A — `V -> V+k` Dynamic Token-Birth Atlas

**Generated UTC:** `2026-12-22T00:38:00Z` | **Report Timestamp:** `2026-12-22T00:35:36Z` | **Schema:** `imm_phase3a_token_birth_v1` | **Scope:** Zero-Gradient Dynamic Vocabulary Expansion (`V = 16,384 -> 16,384 + k`) across `IMM-PureLM-v1.39` (`M_1M`, 3-seed `ddof=1`) & `IMM-PureLM-v1.38` (`XL_10M` Base & Chat-SFT) | **Governance:** `zero_grad_enforced = true`, `b_ext = 0.0`, `strict_load = true`, `device = cpu`, `smoke = false`, `0` `/home/` leaks.

---

## Executive Summary & Governance

1. **Zero-Gradient Token Birth (`V -> V+k`) Verified Clean:** Both max-tier adversarial verifiers (`Gemini 4 Pro`) returned **`APPROVED_CLEAN`** with `0` blockers — Contextual Gate V1 ([`verify_phase3a_token_birth_v1.json`](../public/data/v1_39_delta_mixer/verify_phase3a_token_birth_v1.json), `2026-12-21T22:41:15Z`, resolving `B1..B6`) and Clean-Room Blinded Gate V2 ([`verify_phase3a_token_birth_v2_blinded.json`](../public/data/v1_39_delta_mixer/verify_phase3a_token_birth_v2_blinded.json), `2026-12-21T22:59:45Z`). All `5` evaluated checkpoints passed `strict_load = true` and `zero_grad_enforced = true` with `b_ext = 0.0` (source report: [`token_birth_v_plus_1_report.json`](../public/data/v1_39_delta_mixer/token_birth_v_plus_1_report.json)).
2. **Booth-Minted Initialization (`V1`) Dominates Baselines:** On `v1.39 M_1M` (3-seed `ddof=1`), `imm_booth_minted` reaches **`23.96% ± 17.21%` Top-1**, **`71.88% ± 14.32%` Top-5**, and mean rank **`11.95 ± 9.83`** vs **`0.00%`** Top-1/Top-5 for `subword_mean` (rank `1,061.52 ± 352.20`) and `random_matched_norm` (rank `2,072.66 ± 631.32`). On `v1.38 XL_10M` (both Base and Chat-SFT), `imm_booth_minted` hits **`100.00%` Top-1**, **`1.00` mean rank**, and **`2.230e8x–2.660e8x`** probability mass ratio vs subword chain-rule.
3. **Zero-Oracle Trigger & Fertility Ablation (`V1`):** The symmetric, stopword-free innovation+fertility trigger achieves **`P = 1.0000, R = 1.0000`** on `v1.39 M_1M` and `v1.38 XL_10M Chat-SFT`, and **`P = 1.0000, R = 0.9375`** on `v1.38 XL_10M Base`. Removing the fertility guard (`trigger_ablation_no_fertility`) collapses precision to **`56.55% ± 2.54%`** (`M_1M`), **`58.18%`** (`XL_10M Chat-SFT`), and **`90.91%`** (`XL_10M Base`, `R = 93.75%`).
4. **Compression Without Overwrite Degradation (`V2`):** Minting multi-subword definitions as single `V+1` tokens delivers **`82.61%`** step savings (`4.54%` sequence savings), **`1.048x ± 0.143x`** CPU generation speedup, and **`50.0%` vs `50.0%`** (`0.0 pts` delta) zero-degradation overwrite parity across lags `[32, 128, 256, 512]`.
5. **Simplex Crowding (`V3`) & Phase 3B Motivation:** `base_simplex_ppl` remains **`0.00%` invariant** across `k = 1..1024` on all models. Under static `b_ext = 0.0`, `v1.39 M_1M` (`d=128`) holds a safe crowding ceiling of **`k = 4`** (`fp = 0.47%`, `drift = +0.47%`; climbing to `fp = 2.53%`, `drift = +12.31%` at `k = 1024`), whereas `v1.38 XL_10M` (`d=384`) sees static `b_ext = 0.0` `spurious_fp_rate` climb **`1.40% -> 8.90%`** (Base) and **`1.90% -> 11.80%`** (Chat-SFT), directly motivating **Phase 3B booth-gated `b_ext(t)`**.
6. **Bit-Exact Persistence (`V4`):** Reloading `16384 + k` (`k=4 -> 16,388`) sessions yields **`0.0` max logit diff**, **`0.0` `F13` wipe `L1` diff**, and exact backward-compatible fixed-vocab `O(1)` footprints (**`40,276 B`** `M_1M` + `516 B/tok`; **`83,624 B`** `XL_10M` + `1,540 B/tok`).

### Evaluated Checkpoints (`strict_load = true`, `zero_grad_enforced = true`)

| Model Label | Arm | Tier | `param_sha256` |
| :--- | :---: | :---: | :--- |
| `v1.39_M1M_s101` | `v1_39` | `M_1M` | `382475732a7fa08e9e38a97d51254f1eee6a7ddb06dd8a62b529eca915f7550f` |
| `v1.39_M1M_s102` | `v1_39` | `M_1M` | `57cba9a71bc54925b6d0ac99452701e25dd10b033548c408b379828ce791e284` |
| `v1.39_M1M_s103` | `v1_39` | `M_1M` | `3a5ee64d9e55fe51eb9739a6fe6c5bf696e08a67f891e073b0ae5055f097e590` |
| `v1.38_XL10M_chat_sft` | `v1_38` | `XL_10M` | `69c698c6ded806848b9e669ad26ddac1c8d4537c8bf0cdc946cf8b24e508eca3` |
| `v1.38_XL10M_base` | `v1_38` | `XL_10M` | `79743ca09778887f62490c5d280da58c6b78220de6bc87ee313f60045671e58b` |

---

## 1. Probe `V1` — Booth-Minted Concept Localization & Zero-Oracle Trigger

Each run evaluates `32` novel multi-subword concepts (`n_items = 32`) against two matched-norm controls (`subword_mean` and `random_matched_norm`) plus `32` neutral common-word negatives for trigger calibration (`tau_innov_neutral`, zero hardcoded stopwords). Note (Gate V2 caveat): `prob_mass_ratio_vs_chain` shares an identical chain-rule denominator across all three initializers within each model.

### 1.1 Initializer Comparison (`imm_booth_minted` vs `subword_mean` vs `random_matched_norm`)

| Model / Tier | Initializer | Top-1 Rate | Top-5 Rate | Mean Rank | Prob Mass Ratio vs Chain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v1.39 M_1M`** (3-seed `ddof=1`) | **`imm_booth_minted`** | **`23.96% ± 17.21%`** | **`71.88% ± 14.32%`** | **`11.95 ± 9.83`** | **`3.822e13x ± 5.961e13x`** |
| `v1.39 M_1M` (3-seed `ddof=1`) | `subword_mean` | `0.00% ± 0.00%` | `0.00% ± 0.00%` | `1,061.52 ± 352.20` | `1.945e11x ± 2.812e11x` |
| `v1.39 M_1M` (3-seed `ddof=1`) | `random_matched_norm` | `0.00% ± 0.00%` | `0.00% ± 0.00%` | `2,072.66 ± 631.32` | `5.331e11x ± 9.178e11x` |
| **`v1.38 XL_10M Chat-SFT`** | **`imm_booth_minted`** | **`100.00%`** | **`100.00%`** | **`1.00`** | **`2.230e8x`** (`222,983,682.95x`) |
| `v1.38 XL_10M Chat-SFT` | `subword_mean` | `18.75%` | `40.63%` | `214.03` | `40,120.77x` |
| `v1.38 XL_10M Chat-SFT` | `random_matched_norm` | `3.13%` | `25.00%` | `416.47` | `10,754.60x` |
| **`v1.38 XL_10M Base`** | **`imm_booth_minted`** | **`100.00%`** | **`100.00%`** | **`1.00`** | **`2.660e8x`** (`265,959,725.09x`) |
| `v1.38 XL_10M Base` | `subword_mean` | `12.50%` | `25.00%` | `152.56` | `27,277.51x` |
| `v1.38 XL_10M Base` | `random_matched_norm` | `3.13%` | `6.25%` | `469.97` | `21,452.19x` |

Per-seed `v1.39 M_1M` `imm_booth_minted`: `s101` (`40.63%` Top-1, `84.38%` Top-5, rank `4.19`), `s102` (`6.25%` Top-1, `56.25%` Top-5, rank `23.00`), `s103` (`25.00%` Top-1, `75.00%` Top-5, rank `8.66`).

### 1.2 Zero-Oracle Trigger & No-Fertility Ablation

| Model / Tier | `tau_innov_neutral` | Full Trigger (`P` / `R`) | Counts (`TP / FP / FN / TN`) | No-Fertility Ablation (`P` / `R`) | Ablation `FP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v1.39 M_1M`** (`s101..s103`) | `0.4420` (`0.4506 / 0.4512 / 0.4243`) | **`100.00%` / `100.00%`** | `32 / 0 / 0 / 32` (all 3 seeds) | `56.55% ± 2.54%` / `100.00%` | `25 / 22 / 27` |
| **`v1.38 XL_10M Chat-SFT`** | `0.8250` | **`100.00%` / `100.00%`** | `32 / 0 / 0 / 32` | `58.18%` / `100.00%` | `23` |
| **`v1.38 XL_10M Base`** | `0.8241` | **`100.00%` / `93.75%`** | `30 / 0 / 2 / 32` | **`90.91%` / `93.75%`** | `3` |

---

## 2. Probe `V2` — Compression & Overwrite Parity (`v1.39 M_1M`, 3-Seed `ddof=1`)

Evaluated across distractor lags `[32, 128, 256, 512]` comparing multi-subword prompts against single minted `V+1` tokens:

| Metric | Mean (`± SD`, `ddof=1`) | Per-Seed (`s101 / s102 / s103`) | Verdict |
| :--- | :---: | :---: | :---: |
| **Target Term Step Savings** | **`82.61% ± 0.00%`** (`82.6087%`) | `82.61% / 82.61% / 82.61%` | **PASS** |
| **Full-Sequence Step Savings** | `4.54% ± 0.00%` (`4.5414%`) | `4.54% / 4.54% / 4.54%` | **PASS** |
| **CPU Generation Speedup** | **`1.048x ± 0.143x`** (`1.0482x`) | `0.883x / 1.140x / 1.122x` | **PASS** |
| **Overwrite Acc (Subword vs `V+1`)** | **`50.00%` vs `50.00%`** (`± 0.00%`) | `50.0% / 50.0% / 50.0%` (all lags `32..512`) | **Zero Degradation (`0.0 pts`)** |
| **`L1` Occupancy (Subword vs `V+1`)** | `0.8286` vs `0.8159` | `s101 0.828/0.816`, `s102 0.831/0.816`, `s103 0.827/0.815` | **Bounded** |

---

## 3. Probe `V3` — Full `k = 1..1024` Simplex Crowding Curves (`cos_cap = 0.85`, `b_ext = 0.0`)

Measured over `1,000` evaluation tokens with Gram-Schmidt cosine repulsion (`cos_cap = 0.85`) and static `b_ext = 0.0`. Safe ceiling criterion: `base_ppl_drift_pct <= 1.0%` and `spurious_fp_rate <= 1.0%`.

### 3.1 `IMM-PureLM-v1.39 M_1M` (`d = 128`, 3-Seed Mean, Safe Ceiling `k = 4`, Raw `516 B/tok` / `684 B` w/ Meta at `k = 1024`)

| `k` | `base_simplex_ppl` | `expanded_simplex_ppl` | `base_ppl_drift_pct` | `spurious_fp_rate` | `min_pairwise_angle_deg` | `bytes_per_token` (incl. meta) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `143.58` | `143.89` | `+0.21%` | `0.13%` (`0.00133`) | `90.00°` | `695 B` |
| `4` | `143.58` | `144.26` | **`+0.47%`** | **`0.47%`** (`0.00467`) | `34.19°` | `694 B` |
| `16` | `143.58` | `147.19` | `+2.50%` | `1.50%` (`0.01500`) | `32.28°` | `690 B` |
| `64` | `143.58` | `150.47` | `+4.78%` | `2.17%` (`0.02167`) | `31.90°` | `687 B` |
| `256` | `143.58` | `152.54` | `+6.22%` | `2.17%` (`0.02167`) | `31.90°` | `685 B` |
| `512` | `143.58` | `155.48` | `+8.27%` | `2.23%` (`0.02233`) | `31.90°` | `684 B` |
| `1024` | `143.58` | `161.29` | `+12.31%` | **`2.53%`** (`0.02533`) | `31.90°` | **`684 B`** (`516 B` raw) |

### 3.2 `IMM-PureLM-v1.38 XL_10M` (`d = 384`, Raw `1,540 B/tok` / `1,708 B` w/ Meta at `k = 1024`, `base_ppl` `0.00%` Invariant)

Across all `k = 1..1024`, **`base_simplex_ppl` stays `0.00%` invariant** (`59.09` Base, `62.60` Chat-SFT), proving minted vectors do not perturb base-simplex predictions. However, because `XL_10M` has higher readout norm and `b_ext = 0.0` is static, un-gated false-positive collisions climb from `1.40% -> 8.90%` (Base) and `1.90% -> 11.80%` (Chat-SFT) (`safe_crowding_ceiling_k = 0` without gating), directly motivating **Phase 3B booth-gated `b_ext(t)`**:

| `k` | Base `base_ppl` | Base `exp_ppl` | Base `drift` | Base `fp_rate` | Base `min_angle` | Chat-SFT `base_ppl` | Chat-SFT `exp_ppl` | Chat-SFT `drift` | Chat-SFT `fp_rate` | Chat-SFT `min_angle` | `bytes/tok` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `59.09` | `59.56` | `+0.80%` | **`1.40%`** | `90.00°` | `62.60` | `63.22` | `+0.98%` | **`1.90%`** | `90.00°` | `1,719 B` |
| `4` | `59.09` | `59.90` | `+1.37%` | `1.40%` | `31.88°` | `62.60` | `63.56` | `+1.53%` | `1.90%` | `32.61°` | `1,718 B` |
| `16` | `59.09` | `62.90` | `+6.45%` | `4.80%` | `31.88°` | `62.60` | `67.10` | `+7.19%` | `5.00%` | `32.61°` | `1,714 B` |
| `64` | `59.09` | `67.92` | `+14.94%` | `8.90%` | `31.88°` | `62.60` | `75.18` | `+20.09%` | `11.80%` | `32.61°` | `1,711 B` |
| `256` | `59.09` | `68.45` | `+15.84%` | `8.90%` | `31.88°` | `62.60` | `75.83` | `+21.12%` | `11.80%` | `32.61°` | `1,709 B` |
| `512` | `59.09` | `69.31` | `+17.30%` | `8.90%` | `31.88°` | `62.60` | `76.89` | `+22.82%` | `11.80%` | `32.61°` | `1,708 B` |
| `1024` | `59.09` | `71.15` | `+20.42%` | **`8.90%`** | `31.88°` | `62.60` | `79.13` | `+26.40%` | **`11.80%`** | `32.61°` | **`1,708 B`** (`1,540 B` raw) |

---

## 4. Probe `V4` — Cross-Session Persistence, `F13` Invariance, & Backward-Compat

| Tier / Model | `logits_dim` (`k=4`) | `reload_max_logit_diff` | `f13_wipe_l1_max_diff` | Fixed-Vocab `O(1)` Bytes | Saved Session File (`k=4`) | Raw Bytes / Minted Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1.39 M_1M`** (`s101..s103`) | `16,388` | **`0.0`** | **`0.0`** | **`40,276 B`** | `50,346 B` | **`516 B/tok`** (`4d + 4`) |
| **`v1.38 XL_10M`** (`Base` & `Chat-SFT`) | `16,388` | **`0.0`** | **`0.0`** | **`83,624 B`** | `100,589 B` | **`1,540 B/tok`** (`4d + 4`) |

---

## Model Signatures

| Role | Actual Runtime Model |
| :--- | :--- |
| Orchestrator & Phase 3A Architect | `Gemini 4 Neon` |
| Gate V1 & Clean-Room Blinded Gate V2 Verifiers (`APPROVED_CLEAN`) | `Gemini 4 Pro` |
| Phase 3A Probe Runner, Sanitization, & Atlas Author | `Gemini 4 Flash` |
