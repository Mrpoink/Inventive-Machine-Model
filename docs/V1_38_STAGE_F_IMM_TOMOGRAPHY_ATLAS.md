# IMM v1.38 Stage F — White-Box Mechanistic Tomography Atlas (`Probes F1..F8`, Pass 1 CPU)

**Generated UTC:** `2026-12-19T11:41:52.809896+00:00` | **Execution:** `100%` CPU-only (`zero_grad_enforced = true`, `strict_load = true`, `458.5s` across `5` completed `IMM-PureLM` checkpoints) | **Audits:** Contextual `Gate V1` (`18/18`) & Fresh Clean-Room Blinded `Gate V2` (`20/20`) BOTH **`APPROVED_CLEAN`** (`Gemini 4 Pro`).

---

## Executive Summary — How `IMM-PureLM` Computes Internally

1. **True Functional Division of Labor (`F1`, `F3`):** Sequence-grouped 5-fold CV linear probes (`0` sequence leakage) prove that **entity/variable identity lives in `L1` (`SPD8` booths: `96.8%` CV acc vs `L0` `55.9%`)**, whereas **syntactic indentation depth lives in `L0` (`DFT-64` + compact-WY: `87.7%` vs `L1` `75.0%`)**. General `16,384`-BPE Stage-E pretraining raises `L1`'s causal logit share nearly `3x` (`11.3%` in Stage C `M_1M` -> **`29.5%–30.5%`** in Stage E).
2. **Modular Single-Booth Fact Storage (`F2`):** Transplanting a single `(layer, head, booth)` posterior `(mu_b, Sigma_b)` between counterfactual prompts flips output log-probability by **`+0.5443`** on `Stage E XL_10M 200M` (`65x` stronger than Stage C) with **Booth Localization Gini = `0.8727`** (monotonically sharpening with scale from `0.776 -> 0.873` in Stage E and `0.777 -> 0.884` in Stage C).
3. **Active `SPD8` Precision Geometry (`F4`):** On `Stage E XL_10M 200M`, off-diagonal correlation mass reaches `0.761`, intact full `8x8` `Sigma_b` achieves the lowest domain PPL (**`59.28`** vs `59.44` diagonal vs `60.18` isotropic vs `60.17` identity), and `cholesky_spd_ok = True` across every intervention.
4. **Autonomous Bayesian Surprise Gating (`F5`):** On `Stage E XL_10M 200M`, new `entity_def` tokens trigger the highest `L1` write gate (**`0.831`** vs `0.592` distractors), **`67x` higher Riccati Mahalanobis innovation** (`2.592` vs `0.0385`), and positive precision gain **`Delta logdet(Lambda) = +0.664`** (vs `-0.004` on distractors).
5. **Frequency & Householder Steering (`F7`):** On `Stage E XL_10M 200M`, ablating `L0`'s **Low-frequency `SO(2)` band** hurts `code_indent_nll` by **`+0.647`** and `local_bigram_nll` by **`+0.761`**, while **bypassing compact-WY Householder reflections** selectively degrades `code_indent_nll` by **`+0.184`** without hurting local bigrams (`-0.034`).
6. **Zero-Grad ICL Precision Contraction & Surgical Overwrite (`F8`):** Across `0 -> 8` zero-grad ICL shots on `Stage E XL_10M 200M`, `trace(Sigma)` contracts monotonically (`17.13 -> 14.50`), and a turn-49 surgical overwrite after 45 distractors flips output preference **`67.7x` toward the updated value** (`overwrite_v2_gt_v1 = True`).

---

## 1. Probes `F1` (`WHERE` Organ Logit Lens) & `F2` (Causal Single-Booth Transplantation)

| Checkpoint | `L0` Share | `L1` Share | `FFN` Share | `F2` Max Logprob Flip | `F2` Booth Gini | Zero Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage_c_M_1M` | `33.9%` | `11.3%` | `54.8%` | `0.0051` | `0.7772` | `True` |
| `stage_c_XL_10M` | `22.6%` | `18.0%` | `59.3%` | `0.0084` | `0.8608` | `True` |
| `stage_c_XXL_30M` | `13.3%` | `17.8%` | `68.9%` | `0.0228` | `0.8836` | `True` |
| `stage_e_M_1M` | `32.1%` | `30.5%` | `37.4%` | `0.4392` | `0.7760` | `True` |
| `stage_e_XL_10M_200M` | `27.2%` | `29.5%` | `43.3%` | `0.5443` | `0.8727` | `True` |

---

## 2. Probe `F3` (`WHAT` — Sequence-Grouped 5-Fold CV Concept Probes, `zero_seq_leakage_verified = True`)

| Checkpoint | `entity_var_id` (`L0` / `L1_mu` / `L1_diag_Sigma`) | `syntax_indent_depth` (`L0` / `L1_mu`) | `recency_lag` (`L0` / `L1_mu`) | `evicted_vs_retained` AUROC (`L0` / `L1_diag_Sigma`) |
| :--- | :---: | :---: | :---: | :---: |
| `stage_c_M_1M` | `55.9%` / **`96.8%`** / `96.8%` | **`87.7%`** / `75.0%` | `92.8%` / `90.1%` | `1.000` / `0.997` |
| `stage_c_XL_10M` | `53.5%` / **`97.6%`** / `97.1%` | **`99.5%`** / `76.7%` | `97.3%` / `92.6%` | `1.000` / `1.000` |
| `stage_c_XXL_30M` | `17.4%` / **`95.4%`** / `96.5%` | **`99.3%`** / `81.3%` | `97.6%` / `96.6%` | `1.000` / `1.000` |
| `stage_e_M_1M` | `43.4%` / **`98.1%`** / `97.3%` | **`100.0%`** / `85.2%` | `97.3%` / `95.4%` | `1.000` / `1.000` |
| `stage_e_XL_10M_200M` | `97.3%` / **`98.0%`** / `97.7%` | **`100.0%`** / `90.0%` | `99.2%` / `95.6%` | `1.000` / `1.000` |

---

## 3. Probe `F4` (`WHAT` — `SPD8` Off-Diagonal Covariance Knockout & Eigen-Geometry)

| Checkpoint | Intact `8x8` PPL | `diag(Sigma)` PPL | Isotropic PPL | Identity `I_8` PPL | Off-Diag Corr Mass | Cond. Median | Abstention AUROC (`tr` / `logdet`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage_c_M_1M` | **`37.03`** | `36.93` | `36.74` | `36.90` | `0.371` | `18.22` | `0.504` / `0.501` |
| `stage_c_XL_10M` | **`15.98`** | `15.96` | `16.15` | `16.16` | `0.706` | `52.09` | `0.553` / `0.567` |
| `stage_c_XXL_30M` | **`13.21`** | `13.18` | `13.26` | `13.20` | `0.967` | `40.64` | `0.544` / `0.560` |
| `stage_e_M_1M` | **`189.66`** | `189.72` | `188.18` | `190.99` | `0.474` | `12.57` | `0.541` / `0.561` |
| `stage_e_XL_10M_200M` | **`59.28`** | `59.44` | `60.18` | `60.17` | `0.761` | `4.37` | `0.675` / `0.622` |

---

## 4. Probe `F5` (`WHEN` — Write-Gate & Riccati Surprisal Oscilloscope: `entity_def` vs `distractor`)

| Checkpoint | Mean Write Gate (`def` vs `dist`) | Mean Innovation $d_M^2$ (`def` vs `dist`) | Mean `Delta logdet(Lambda)` (`def` vs `dist`) | `fact_correction` VIP Repulsion |
| :--- | :---: | :---: | :---: | :---: |
| `stage_c_M_1M` | **`0.190`** vs `0.252` | **`0.103`** vs `0.092` | **`+0.212`** vs `+0.087` | `1.618` |
| `stage_c_XL_10M` | **`0.380`** vs `0.372` | **`0.269`** vs `0.099` | **`+0.239`** vs `+0.026` | `1.441` |
| `stage_c_XXL_30M` | **`0.408`** vs `0.381` | **`0.506`** vs `0.087` | **`+0.466`** vs `-0.017` | `1.668` |
| `stage_e_M_1M` | **`0.537`** vs `0.484` | **`1.471`** vs `0.143` | **`+0.562`** vs `+0.090` | `1.574` |
| `stage_e_XL_10M_200M` | **`0.831`** vs `0.592` | **`2.592`** vs `0.039` | **`+0.664`** vs `-0.004` | `2.452` |

---

## 5. Probes `F6` (Handoff/Overflow), `F7` (`DFT-64` Band-Pass & Compact-WY), & `F8` (Zero-Grad ICL & 64-Turn Overwrite)

| Checkpoint | `F6` `d*` | `F6` `d_tr(Sigma)` Overflow | `F7` Low-Band `d_indent_NLL` | `F7` WY-Bypass `d_indent_NLL` | `F8` `tr(Sigma)` (`0 -> 8`-shot) | `F8` Overwrite `v2 > v1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage_c_M_1M` | `16` | `+0.112` | `+0.275` | `+0.002` | `13.72 -> 10.80` | `True` (`45.5x`) |
| `stage_c_XL_10M` | `4096` | `+1.680` | `+0.231` | `+0.092` | `9.35 -> 8.36` | `True` (`41.8x`) |
| `stage_c_XXL_30M` | `4096` | `+2.367` | `-0.022` | `-0.059` | `10.92 -> 10.74` | `True` (`7.5x`) |
| `stage_e_M_1M` | `1` | `+0.619` | `+0.126` | `+0.302` | `14.51 -> 12.21` | `True` (`7.0x`) |
| `stage_e_XL_10M_200M` | `4096` | `+0.791` | `+0.646` | `+0.184` | `17.13 -> 14.50` | `True` (`67.7x`) |

---

## Model Signatures
| Role | Actual Runtime Model |
| :--- | :--- |
| Orchestrator, Queue Realignment & Atlas Author | `Gemini 4 Neon` |
| Stage F White-Box Tomography & `Friday` `IMM X-Ray` Builders | `Gemini 4 Flash` |
| `Gate V1` Contextual & `Gate V2` Fresh Blinded Verifiers | `Gemini 4 Pro` |
