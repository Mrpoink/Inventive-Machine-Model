# Stage 10b Wall 2 Verdict: Frozen Qwen3-0.6B Real-Text Grounding & X-Ray

- **Overall Gates Passed (`gates_passed`):** `False`
- **Seeds:** `51..60` (`n=10`), Repeat `51_repeat` (`max_abs_diff = 0.00e+00`), Blind `8`
- **Pool Wall Clock:** `3294.2 s` on RTX 3060 (`--workers 1`)
- **Governance:** `zero_oracle_ast_violations_max = 0`, `zero_prefix_ce_diff_max = 0.022744`, `public_beat_claim = false`, `is_general_model = false`

## Task B1: ProPara R2 Next-State (10-Seed Summary)

| Arm | Trainable | Held Acc | Held NLL | Held F1 | Seen Acc | Held t>=1 | Held para2+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0p-Majority-Present` | 0 | 0.6173 ± 0.0000 | 0.9320 ± 0.0000 | 0.2545 | 0.4940 | 0.4545 | 0.5128 |
| `0p-ActionStep-Empirical` | 0 | 0.8272 ± 0.0000 | 0.4292 ± 0.0000 | 0.6116 | 0.6766 | 0.8030 | 0.7692 |
| `10b-Qwen3-CausalHead` | 88,003 | 0.6204 ± 0.0269 | 0.8685 ± 0.0190 | 0.4618 | 0.5545 | 0.5773 | 0.5154 |
| `10b-Qwen3-GatedDeltaNet` | 88,531 | 0.6358 ± 0.0284 | 0.8571 ± 0.0264 | 0.4594 | 0.5452 | 0.5939 | 0.5308 |
| `10b-Qwen3-IMMv2-Episodic` | 88,281 | 0.6611 ± 0.0152 | 0.8280 ± 0.0133 | 0.4814 | 0.5581 | 0.6121 | 0.5821 |
| `10b-Qwen3-IMMv2-Persistent` | 88,281 | 0.6599 ± 0.0128 | 0.8299 ± 0.0111 | 0.4812 | 0.5587 | 0.6091 | 0.5769 |

- `10b-Qwen3-IMMv2-Persistent` `mdl_auroc`: **0.4807 ± 0.0477** (R2 ref `0.4304`)
- Paired Wilcoxon (`10b-Qwen3-IMMv2-Persistent` Held Acc): vs `0p-Majority-Present` `Δ=+0.0426` (`p=0.00195`); vs `0p-ActionStep-Empirical` `Δ=-0.1673` (`p=0.00195`); vs `10b-Qwen3-CausalHead` `Δ=+0.0395` (`p=0.00391`); vs `10b-Qwen3-GatedDeltaNet` `Δ=+0.0241` (`p=0.00781`); vs `10b-Qwen3-IMMv2-Episodic` `Δ=-0.0012` (`p=1.00000`).

## Task B2: LongMemEval-Oracle 16 Sessions (10-Seed Summary)

| Arm | Trainable | Sub Recall | Token F1 | Stale Intr % | Bal Abs % | Abs Rec % | NonAbs Spec % | GC PPL | GC Drift % | Extra Tok | Lat (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10b-Qwen3-NoMemory` | 0 | 0.0476 ± 0.0000 | 0.1082 ± 0.0000 | 7.41% | 48.46% | 9.09% | 87.83% | 14.89 | +0.00% | 0.0 | 25.9 |
| `10b-Qwen3-TurnRAG-Top4` | 0 | 0.1376 ± 0.0000 | 0.1201 ± 0.0000 | 14.81% | 55.39% | 18.18% | 92.59% | 16.60 | +11.46% | 261.3 | 80.7 |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 1,199,138 | 0.0481 ± 0.0118 | 0.1397 ± 0.0279 | 6.67% | 49.30% | 17.27% | 81.32% | 12.38 | -16.85% | 0.0 | 38.7 |
| `10b-Qwen3-IMMv2-Hybrid` | 1,199,811 | 0.0487 ± 0.0111 | 0.1323 ± 0.0209 | 7.04% | 49.12% | 24.55% | 73.70% | 11.43 | -23.29% | 0.0 | 56.9 |

### B2 Paired Wilcoxon (`10b-Qwen3-IMMv2-Hybrid` vs Rivals)
- `10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-NoMemory`: substring_recall: `Δ=+0.0011` (`p=0.97656`), token_f1: `Δ=+0.0242` (`p=0.00977`), balanced_abstention_acc_pct: `Δ=+0.6638` (`p=0.47656`), stale_fact_intrusion_pct: `Δ=-0.3704` (`p=1.00000`)
- `10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-TurnRAG-Top4`: substring_recall: `Δ=-0.0889` (`p=0.00195`), token_f1: `Δ=+0.0122` (`p=0.10547`), balanced_abstention_acc_pct: `Δ=-6.2626` (`p=0.00195`), stale_fact_intrusion_pct: `Δ=-7.7778` (`p=0.00781`)
- `10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-GatedDeltaNet-Adapter`: substring_recall: `Δ=+0.0005` (`p=1.00000`), token_f1: `Δ=-0.0074` (`p=0.92188`), balanced_abstention_acc_pct: `Δ=-0.1732` (`p=0.37500`), stale_fact_intrusion_pct: `Δ=+0.3704` (`p=0.91797`)
- `10b-Qwen3-GatedDeltaNet-Adapter_vs_10b-Qwen3-NoMemory`: token_f1: `Δ=+0.0316` (`p=0.00195`)

## Mechanistic X-Ray Summary (10 Seeds)

| Diagnostic | Mean ± Std |
|---|---:|
| `h_mid_erank` | 1.0594 ± 0.0000 |
| `e_obs_erank` | 14.2730 ± 3.6838 |
| `erank_ratio_eobs_over_hmid` | 13.4723 ± 3.4771 |
| `snr_state_over_phrasing_hmid` | 0.0537 ± 0.0000 |
| `snr_state_over_phrasing` | 0.0196 ± 0.0028 |
| `propara_mdl_auroc` | 0.4807 ± 0.0477 |
| `propara_r2_mdl_auroc_ref` | 0.4304 ± 0.0000 |
| `cusum_update_vs_filler_spike_ratio` | 1.2052 ± 0.0712 |
| `cusum_update_trigger_recall` | 0.9444 ± 0.0436 |
| `online_em_pronoun_max_prob` | 0.9661 ± 0.0047 |
| `hardchi2_active_cabs_per_user` | 8.0000 ± 0.0000 |
| `hybridkv_ans_vs_filler_gate_ratio` | 1.2650 ± 0.2307 |

## Blind Seed 8 Holdout

- **B1:** `IMMv2-Persistent` Held Acc `0.6975` (`mdl_auroc=0.5035`), `GatedDeltaNet` `0.5741`, `0p-ActionStep-Empirical` `0.8272`.
- **B2:** `10b-Qwen3-NoMemory` (rec=0.0476, f1=0.1082, bal_abs=48.5%, drift=+0.0%), `10b-Qwen3-TurnRAG-Top4` (rec=0.1376, f1=0.1201, bal_abs=55.4%, drift=+11.5%), `10b-Qwen3-GatedDeltaNet-Adapter` (rec=0.0423, f1=0.1316, bal_abs=58.2%, drift=-22.7%), `10b-Qwen3-IMMv2-Hybrid` (rec=0.0423, f1=0.1360, bal_abs=53.4%, drift=-16.6%)

## Pre-Locked Gate Evaluation

| Gate | Observed | Threshold | Status |
|---|---|---|---|
| `repeat_determinism` | `0.0000` | `<= 0.0001` | **PASS** |
| `zero_oracle_ast` | `0` | `== 0` | **PASS** |
| `param_parity_b1_b2` | `{"b1_ok": true, "b2_gdn": 1199138, "b2_imm": 1199811}` | `B1 [85.5k,94.5k], B2 [1.14M,1.26M] +-5%` | **PASS** |
| `b1_held_acc_min` | `0.6599` | `>= 0.7` | **FAIL** |
| `b1_must_beat_floors` | `{"vs_majority": {"mean_diff": 0.042592592592592626, "p_two_sided": 0.001953125}, "vs_actionstep": {"mean_diff": -0.16728395061728396, "p_two_sided": 0.001953125}}` | `diff > 0 & p <= 0.05` | **FAIL** |
| `b1_mdl_auroc_min` | `0.4807` | `>= 0.65` | **FAIL** |
| `b2_substring_recall_min` | `0.0487` | `>= 0.25` | **FAIL** |
| `b2_token_f1_min` | `0.1323` | `>= 0.2` | **FAIL** |
| `b2_stale_intrusion_max` | `7.0370` | `<= 10.0` | **PASS** |
| `b2_balanced_abstention_acc_min` | `49.1246` | `>= 65.0` | **FAIL** |
| `b2_abs_recall_min` | `24.5455` | `>= 25.0` | **FAIL** |
| `b2_gen_chat_ppl_abs_drift_max` | `23.2894` | `<= 15.0` | **FAIL** |
| `b2_must_beat_nomem` | `{"substring_recall": {"mean_diff": 0.001058201058201058, "p_two_sided": 0.9765625}, "token_f1": {"mean_diff": 0.02417202215939091, "p_two_sided": 0.009765625}}` | `diff > 0 & p <= 0.05` | **FAIL** |
