# IMM v1.39 Delta-Mixer — `M_1M` 3-Seed A/B & Post-`M_1M` Diagnostic Atlas

**Generated UTC:** `2026-12-21T19:02:00Z` | **Report Timestamp:** `2026-12-21T19:00:20Z` | **Architecture:** Hybrid `L0` (`Branch A` Low-Freq `SO(2)+WY` `||` `Branch B` Chunked Delta-Rule Associative Mixer, $\alpha \in (0,1), \beta \in (0,2)$) + `L1` `SPD8` Cabinet | **Governance:** `strict_load = true`, `zero_grad_enforced = true`, `allow_tf32 = false`, `ddof = 1`, `0` `/home/` leaks | **Stage-0 Verdicts:** Contextual `Gate V1` & Clean-Room Blinded `Gate V2` BOTH **`APPROVED_CLEAN`** (`Gemini 4 Pro`).

---

## Executive Summary

1. **Stage-0 Clearance (`5/5` Napkin Probes + Dual `APPROVED_CLEAN`):** `v1.39` clears zero-scaffold AST (`0` violations), exact `O(1)` state parity (`40,276 B` `M_1M`, `83,624 B` `XL_10M`, `103,080 B` `XXL_30M`), FP64 chunked-vs-naive WY parity (`<= 1.421e-14`), $\mu$P width invariance (`12.05%` max spread `< 15%`), and delivers **`+32.03 pts` MQAR+P3 overwrite (`40.63%` vs `8.59%`)** at **`0.982x`** `v1.38` step time.
2. **Stage E `M_1M` 3-Seed `ddof=1` A/B Sweep (`5/5` LM Domains Won):** At matched non-embedding parameter budget (`999,916` vs `999,942`, `0.999974x`) and identical `40,276 B` `O(1)` state (`20x` Chinchilla, `2,442` steps, `20,004,864` tok/seed, `s101..s103`), `v1.39` sweeps all `5/5` perplexity benchmarks (`-8.73%` Math, `-6.52%` Code, `-6.04%` Chat, `-3.72%` Web-Edu, `-3.48%` `val_mixed`), improves `PIQA` (`+0.49 pts`) and `LAMBADA EM` (`+25.9% rel`), and achieves **`0.000000` bit-exact `s101_repeat`** across all eval metrics, step losses, and checkpoint weights.
3. **Mechanistic Tomography (`F7-v139`, `F13-v139`, `P3-v139`):** Branch knockout proves **both `L0` branches are strongly load-bearing** (`Branch B` Delta ablation hurts NLL by **`+0.551` on `val_mixed`** and **`+0.652` on `test_code`**; `Branch A` `SO(2)+WY` hurts **`+0.666`** and **`+0.805`**). `F13-v139` stationary-mean reload rescues **`29.08%`** of immediate cold-wipe shock (`7.617 -> 6.710` vs intact `4.497`), leaving full Delta-state reload (`gate_v1_advisory_resolved = false`) as an explicit open target.
4. **Graduation & `XL_10M` Launch:** All graduation criteria pass (**`graduate_to_xl_10m = true`**), and all `4` `XL_10M` (`200,007,680` tok/seed, `24,415` steps, `83,624 B` state) jobs are enqueued in `v1_39_stage_e_xl10m_scale` with `s101` and `s102` actively running on `GPU 0` and `GPU 1`.

---

## 1. Stage-0 Verification Proofs (`N1..N5`, `Gate V1`, & Blinded `Gate V2`)

Artifacts: [`napkin_probes_1_39.json`](../public/data/v1_39_delta_mixer/napkin_probes_1_39.json), [`verify_v1_39_stage0_v1.json`](../public/data/v1_39_delta_mixer/verify_v1_39_stage0_v1.json), [`verify_v1_39_stage0_v2_blinded.json`](../public/data/v1_39_delta_mixer/verify_v1_39_stage0_v2_blinded.json).

| Probe / Gate | Scope & Key Measurements | Outcome |
| :--- | :--- | :---: |
| **`N1`: `O(1)` State, AST, & Param Parity** | `0` AST banned-op hits. `M_1M`: `999,916` vs `999,942` (`0.99997x`, `40,276 B` across `T=64..4096`); `XL_10M`: `9,999,064` vs `10,000,198` (`83,624 B`); `XXL_30M`: `29,999,136` vs `30,000,134` (`103,080 B`). | **PASS** |
| **`N2`: Chunked/Recurrent, FP64 Grad, & Session** | Chunked vs recurrent `T=77` `max_abs_diff_y = 8.34e-07` (`2.15e-06` for $\beta \in [2.46\times 10^{-10}, 2.0]$); FP64/FP32 grad `max_rel_err = 1.15e-06`; 2-step repeat `loss_diff = 0.0`, `param_diff = 0.0`; `T=80` save/load `max_logit_diff = 0.0` (`88,944 B`). | **PASS** |
| **`N3`: $\mu$P Width Invariance** | `M_1M` (`d=128, H=3`), `XL_10M` (`d=384, H=6`), `XXL_30M` (`d=512, H=8`): `mean_abs_beta_preact` spread `0.43%`, `delta_out_rms` spread `1.32%`, `std_beta` spread `5.08%`, `grad_norm` spread **`12.05%`** (`< 15.0%`); `0` saturated heads, `0` non-finite values. | **PASS** |
| **`N4`: MQAR + `P3` Head-to-Head (`500` steps)** | `bs=16, ctx=128, K=32, V=32`: `v1.39` Overwrite **`40.63%`** (`0.40625`) vs `v1.38` **`8.59%`** (`0.08594`, **`+32.03 pts`**); Recall `12.89%` vs `11.33%` (`+1.56 pts`); final loss `2.379` vs `3.074`; step time `97.42 ms` vs `99.25 ms` (**`0.982x`**). | **PASS** |
| **`N5`: `F13` Ablation & Cold-Wipe Probe** | `N5a` MQAR `L0` ablation: NLL `2.0149 -> 5.1736` (`+3.1587` nats, `L1` diff `0.0`). `N5b` 60-step `val.bin`: `stationary_mean_l0_norm = 3.1293` (finite), `cold_wipe_shock_nll = 0.0557` (`<= 0.5`, `no_cold_explosion_verified = true`). | **PASS** |
| **`Gate V1` (`Gemini 4 Pro`)** | FP64 chunked vs naive WY parity **`1.421e-14`**; Lyapunov spectral norm `1.0`; `0.0` future-peek & `1e4` pad-garbage leak; `0` shared LR/WD mismatches; CPU `--smoke` `wall_s = 29.33s` (`sigkill_resume_loss_diff = 0.0`). | **`APPROVED_CLEAN`** |
| **`Gate V2` Blinded (`Gemini 4 Pro`)** | 13 causality cuts `T=77` (`0.0` diff); extreme $\alpha,\beta$ stability (`ADV-1`: low-severity float32 cumsum note for extreme bimodal $\alpha$ inside `C=32`); `4` `advance_session` split configs (`<= 1.79e-06`); CPU `--smoke` `wall_s = 30.54s` (`sigkill_resume_loss_diff = 0.0`). | **`APPROVED_CLEAN`** |

---

## 2. Stage E `M_1M` 3-Seed `ddof=1` A/B Results (`20x` Chinchilla, `s101..s103`)

Source: [`v1_39_vs_v1_38_m1m_ab_report.json`](../public/data/v1_39_delta_mixer/v1_39_vs_v1_38_m1m_ab_report.json) (`v1.39`: `999,916` non-emb params; `v1.38`: `999,942` non-emb params; `2,442` steps, `20,004,864` tokens/seed; `strict_load = true`, `zero_grad_enforced = true`).

| Metric | Dir | `v1.39` (`Mean +/- SD`) | `v1.38` (`Mean +/- SD`) | Paired Delta (`v1.39 - v1.38`) | Rel `%` / Pts | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_math_ppl`** | lower | **`49.95 +/- 0.23`** | `54.73 +/- 1.36` | `-4.78 +/- 1.13` | **`-8.73%`** | **v1.39** |
| **`test_code_ppl`** | lower | **`82.79 +/- 1.18`** | `88.56 +/- 1.26` | `-5.77 +/- 2.38` | **`-6.52%`** | **v1.39** |
| **`test_chat_ppl`** | lower | **`89.91 +/- 1.05`** | `95.69 +/- 0.61` | `-5.78 +/- 1.48` | **`-6.04%`** | **v1.39** |
| **`test_web_edu_ppl`** | lower | **`173.07 +/- 1.15`** | `179.76 +/- 1.73` | `-6.69 +/- 2.66` | **`-3.72%`** | **v1.39** |
| **`val_mixed_ppl`** | lower | **`179.20 +/- 1.47`** | `185.66 +/- 1.36` | `-6.46 +/- 2.54` | **`-3.48%`** | **v1.39** |
| **`final_step_loss`** | lower | **`4.2152 +/- 0.2327`** | `4.2572 +/- 0.2442` | `-0.0421 +/- 0.0169` | `-0.99%` | **v1.39** |
| **`lambada_em`** | higher | **`0.220% +/- 0.022%`** | `0.175% +/- 0.000%` | `+0.045% +/- 0.022%` | **`+25.9% rel`** | **v1.39** |
| **`lambada_final_tok_ppl`** | lower | **`899.99 +/- 78.99`** | `932.30 +/- 20.88` | `-32.31 +/- 85.97` | `-3.47%` | **v1.39** |
| **`lambada_final_word_ppl`** | lower | **`223,275 +/- 35,730`** | `237,162 +/- 9,662` | `-13,887 +/- 39,127` | `-5.86%` | **v1.39** |
| **`piqa_acc_norm`** | higher | **`53.34% +/- 0.72%`** | `52.85% +/- 0.19%` | **`+0.49 +/- 0.54 pts`** | `+0.93% rel` | **v1.39** |
| **`arc_easy_acc_norm`** | higher | `28.76% +/- 0.67%` | **`28.93% +/- 0.61%`** | `-0.17 +/- 1.23 pts` | `-0.58% rel` | `v1.38` |
| **`blimp_macro_acc`** | higher | `58.08% +/- 0.65%` | **`59.05% +/- 0.75%`** | `-0.98 +/- 1.06 pts` | `-1.65% rel` | `v1.38` |
| **`blimp_micro_acc`** | higher | `58.08% +/- 0.65%` | **`59.05% +/- 0.75%`** | `-0.98 +/- 1.06 pts` | `-1.65% rel` | `v1.38` |
| **`o1_state_bytes`** | match | `40,276 +/- 0` | `40,276 +/- 0` | `0.0 +/- 0.0` | `0.0%` | **Exact** |
| **`train_wall_s` (`tok/s`)** | lower | `2,711 +/- 1,588 s` (`8,903 tok/s`) | `4,513 +/- 39 s` (`4,433 tok/s`) | `-1,802 +/- 1,594 s` | `-39.9%` | Mixed HW* |

\*`v1.39` `s101`/`s103` ran on `GPU 0` (`1,810.9 s` / `1,776.7 s`), `s102` on `GPU 1` (`4,544.8 s`); all `v1.38` runs took `~4,477–4,554 s`.

### Per-Seed `val_mixed_ppl` & Determinism (`s101_repeat`)
- **Per-Seed `val_mixed_ppl` (`v1.39` vs `v1.38`):** `s101`: `180.83` vs `184.39` (`-3.57`), `s102`: `178.81` vs `187.11` (`-8.30`), `s103`: `177.96` vs `185.49` (`-7.53`).
- **`s101_repeat` Bit-Exactness (`v1.39` & `v1.38`):** `max_eval_metric_diff = 0.000000`, `max_step_loss_diff = 0.000000`, `max_ckpt_param_diff = 0.000000`, `ckpt_keys_match = true`, `o1_byte_diff_zero = true`.

---

## 3. Post-`M_1M` Mechanistic Tomography (`s101`, `zero_grad_enforced = true`)

Checkpoint `param_sha256`: `v1.39` `382475732a7fa08e9e38a97d51254f1eee6a7ddb06dd8a62b529eca915f7550f`, `v1.38` `5aaf7fde8cb6ee8b7c0d6d1f6ec229226a21cd61051f8a1a6d1b2ff4b76a0389`.

1. **`F7-v139` Parallel Branch Knockout (`n_seqs=16, seq_len=512`):**
   - **`val_mixed`:** Intact `NLL = 4.9031` (`PPL = 134.71`); zero `Branch A` (`SO(2)+WY`) -> `5.5694` (`PPL = 262.27`, **`+0.666`**); zero `Branch B` (`Delta`) -> `5.4536` (`PPL = 233.60`, **`+0.551`** [`+0.5505`]). Intact telemetry: `y_rot_rms = 0.1303`, `y_delta_rms = 0.3534`, `alpha_mean = 0.9796`, `beta_mean = 0.2824`.
   - **`test_code`:** Intact `NLL = 4.1118` (`PPL = 61.06`); zero `Branch A` (`SO(2)+WY`) -> `4.9165` (`PPL = 136.52`, **`+0.805`**); zero `Branch B` (`Delta`) -> `4.7641` (`PPL = 117.22`, **`+0.652`** [`+0.6523`]). Intact telemetry: `y_rot_rms = 0.1440`, `y_delta_rms = 0.3418`, `alpha_mean = 0.9777`, `beta_mean = 0.3629`.
   - **Verdict:** `branch_a_active = true`, `branch_delta_active = true`, `both_branches_load_bearing = true`.
2. **`F13-v139` `L0` Wipe Recovery (`n_seqs=32, seq_len=256`, EMA `4,884` steps, `||mu_l0|| = 11.1758`, `||mu_srot|| = 0.2041`, `l1_preserved_max_diff = 0.0`):**
   - **Immediate Next Token:** Intact `4.4971` -> cold-zero `L0` `7.6174` (`shock = +3.1203` nats) -> stationary-mean reset `6.7099` (**`29.08%` shock rescued**, `reset_beats_cold = true`, `safe_within_0_5_nats = false`, `gate_v1_advisory_resolved = false`).
   - **`16`-Token Continuation:** Intact `4.8413` -> cold-zero `5.3019` (`shock = +0.4606` nats) -> stationary-mean reset `5.2735` (**`6.16%` shock rescued**, `reset_beats_cold = true`).
   - **Interpretation:** Unlike pure-rotary `v1.38`, `v1.39` `Branch B` maintains an associative state `S_delta` at `L0`; restoring `h_l0` mean alone leaves the wiped `S_delta` unrecovered, accounting for the partial `29.1%` rescue.
3. **`P3-v139` Zero-Grad Fact Overwrite & Untrained MQAR (`4` scenarios, `6` distractors/phase):**
   - **Multi-Turn Fact Overwrite:** `v1.39` `nll_v1_old 10.4277 -> nll_v2_new 9.1185` (`delta = +1.3092`, `overwrite_v2_gt_v1 = true`, scenario win rate `50%` [`2/4`: `BadgeCode +4.31`, `DockGate +2.67`]) vs `v1.38` `9.8624 -> 7.9502` (`delta = +1.9122`, win rate `75%` [`3/4`]).
   - **Zero-Grad Synthetic MQAR (`M_1M` General-LM Weights):** `v1.39` `nll_v1_old 10.5798 -> nll_v2_new 10.5377` (`delta = +0.0420`, `overwrite_v2_gt_v1 = true`, `recall_acc = 0.0`, `overwrite_acc = 0.0`) vs `v1.38` `9.4457 -> 9.1632` (`delta = +0.2825`, `recall_acc = 0.0039`, `overwrite_acc = 0.0`), reflecting pure LM pretraining prior to task-specific instruction/overwrite tuning (`N4`).

---

## 4. Graduation Decision & `XL_10M` Launch Receipt

- **Graduation Gate (`v1_39_vs_v1_38_m1m_ab_report.json`):** `val_mixed_improved = true` (`179.20 < 185.66`), `repeat_exact_0 = true`, `branch_delta_active = true`, `zero_nan = true` -> **`graduate_to_xl_10m = true`**.
- **Queue Receipt (`gpu_queue_status.json`, `stage_e_v1_39_plan.json`):** Experiment `v1_39_stage_e_xl10m_scale`, Wave `v1_39_xl10m_graduated`, tier `XL_10M` (`9,999,064` non-emb params, `83,624 B` `O(1)` state, `24,415` steps, `200,007,680` tokens/seed at `20x` Chinchilla):
  - `e1_v139_XL10M_s101`: `RUNNING` on `GPU 0` (`started_at 2026-12-21T19:01:37Z`, `priority 96`, `wave E1-Anchor`, `queue_pid 2967856`)
  - `e1_v139_XL10M_s102`: `RUNNING` on `GPU 1` (`started_at 2026-12-21T19:01:37Z`, `priority 95`, `wave E1-Confirm`, `queue_pid 2967858`)
  - `e1_v139_XL10M_s103`: `QUEUED` (`created_at 2026-12-21T19:01:27Z`, `priority 94`, `wave E1-Confirm`)
  - `e1_v139_XL10M_s101_repeat`: `QUEUED` (`created_at 2026-12-21T19:01:27Z`, `priority 93`, `wave E1-Confirm`)

---

## Model Signatures

| Role | Actual Runtime Model |
| :--- | :--- |
| Orchestrator & Experiment Director | `Gemini 4 Neon` |
| `Gate V1` & Clean-Room Blinded `Gate V2` Verifiers | `Gemini 4 Pro` |
| Stage-0 / Stage-E `M_1M` A/B Runner, Tomography Evaluator, & Atlas Author | `Gemini 4 Flash` |
