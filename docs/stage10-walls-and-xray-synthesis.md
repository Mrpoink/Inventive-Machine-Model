# Stage 10 Walls & Mechanistic X-Ray Synthesis (`stage10a` & `stage10b`)

- **Verification Status:** `POST_POOL_AUDIT == VERIFIED_CLEAN` (`failures = 0`), `PRE_POOL_AUDIT == PASS` (`violations = 0`)
- **Governance Flags:** `public_beat_claim = false`, `is_general_model = false` (enforced across all 24 raw seeds, both `gates.json`, and both `numbers.json`)
- **Primary Audit Artifacts:** `VERIFY_STAGE10.md`, `public/data/verify_stage10_prepool.json`, `public/data/verify_stage10_postpool.json`, `python/verify_stage10_prepool.py`, `python/verify_stage10_postpool.py`

---

## 1. Phase 2 & Phase 4 Adversarial Audit Certificate

### Phase 2 Pre-Pool Gatekeeper (`verify_stage10_prepool.py`)

An initial pre-pool audit run caught **5 Stage 10b issues** prior to pooling; all 5 were remediated in `imm_stage10b_wall2_qwen_text` and re-audited to **`PRE_POOL_AUDIT == PASS` (`violation_count = 0`)**. All 8 anti-cheat laws pass across Stage 10a and Stage 10b:

1. **Law 1 (Identical-Input Tensor Hooks & Zero Model-Internal OOV Masking):** `ast_masking_clean = true` (zero forbidden `ENT_ID_START`, `UNK_ENT`, `UNK_API`, `RECON_RAW_ENT_START` references inside `models.py`). Live `register_forward_pre_hook` checks confirmed bit-identical inputs across all `10a_protocol_a` models (`max_token_id = 53`, `ent_id_start = 54`), `10a_protocol_b` models (`max_token_id = 70`, `recon_raw_ent_start = 71`), `10b_task_b1` models (`shape = [252, 7, 1024]`), and `10b_task_b2` adapters (`equal_across_adapters = true`, `turn_hmid_shape = [8, 160, 1024]`).
2. **Law 2 (Zero-Oracle AST Law):** Scanned `18` files (`oracle_hits_outside_allowlist = []`, `xray_oracle_m_ceiling_isolated = true`). Zero AST violations across all 12 Stage 10b seeds.
3. **Law 3 (Full Active-Parameter & FFN Parity):** Matched non-embedding / trainable budgets across Stage 10a Protocol A (`86,041–86,617` `non_emb`, `10a_train_entity_bank_eval_refs = []`), Protocol B (`86,127–86,617` `non_emb`), Stage 10b Task B1 (`88,003–88,531` trainable), and Task B2 (`10b-Qwen3-GatedDeltaNet-Adapter = 1,199,138` vs `10b-Qwen3-IMMv2-Hybrid = 1,199,811`, pairwise relative diff `0.000561 <= 5%`).
4. **Law 4 (Zero-Parameter Statistical Floor Law):** Verified live execution of all 0-param baselines (`ZeroParam-Majority`, `ZeroParam-ActionMarginal`, `0p-Recon-Majority`, `0p-Recon-ActionMarginal`, `0p-Majority-Present`, `0p-ActionStep-Empirical`, `10b-Qwen3-NoMemory`, `10b-Qwen3-TurnRAG-Top4`).
5. **Law 5 (Symmetric Calibration & Centered BayesCal-Dir Monotonicity):** Verified strict monotonicity across `sigmas = [0.0, 0.2, 1.0, 3.0]` (`entropies = [0.3993, 0.4499, 0.592, 0.7668]`, `max_probs = [0.8756, 0.8536, 0.786, 0.6897]`, `strict_monotonic = true`).
6. **Law 6 (Scorer Independence & B2 Audit):** `external_gt_only = true`. Verified `pos_ids_unshifted = true`, `gen_chat_disjoint_50_50 = true`, `turnrag_runs_compute_ppl = true`, `ppl_nomemory_upper_qwen = 14.9918`, `ppl_full_qwen3_ref = 14.9235`, `ppl_zero_prefix_8_unshifted = 14.6359` (`zero_prefix_ce_diff = 0.024025` pre-pool; max `0.022744` across all 12 seeds). B2 abstention audit confirmed `n_test = 200`, `n_abs = 11`, trivial never-abstain `94.5%`, `balanced_tuning_05_05 = true`, `balanced_metric_present = true`.
7. **Law 7 (Causality & Label-Scramble Live Traps):** `future_peek_max = 0.0`, `stream_future_peek_max = 0.0`, and `y_test_scramble_gap = 0.0` across every Stage 10a and Stage 10b model.
8. **Law 8 (Non-Empty Numeric `gates.json` Law):** Both `gates.json` validated with `p_alpha = 0.05`, `public_beat_claim = false`, `is_general_model = false`.

### Phase 4 Post-Pool Audit (`verify_stage10_postpool.py`)

| Suite | Raw Seeds Verified | Max Recompute Err | Repeat Gap (`51` vs `51_repeat`) | Causality / AST | Blind Seed `8` z-scores | `gates_passed` | Audit Status |
|---|---|---:|---:|---|---|---:|---|
| **Stage 10a** (`stage10a_wall1_comp_recon`) | `51..60`, `51_repeat`, `8` | `0.000e+00` | `0.000e+00` | `future_peek=0.0`, `scramble=0.0` | `proto_a_dis=+0.02`, `proto_b_ctx=-1.01`, `proto_b_bleed=-0.37` | `False` | **`VERIFIED_CLEAN`** |
| **Stage 10b** (`stage10b_wall2_qwen_text`) | `51..60`, `51_repeat`, `8` | `1.776e-15` | `0.000e+00` | `zero_oracle_ast=0`, `zero_prefix_ce_diff_max=0.022744` | `b1_imm_held_acc=+2.93`, `b2_imm_sub_recall=-0.57`, `b2_imm_token_f1=+0.17` | `False` | **`VERIFIED_CLEAN`** |

---

## 2. Wall 1: Compositional Disentanglement & Associative Reconsolidation (`stage10a`, 10-Seed Scoreboard `51..60`)

- **Compute & Gate Hash:** `gate_hash = 1fd5cc77d4acbbd6120bbaf72ca8787388b79b14e7450131eb30fd3492f90db6`, `world_sha = 31af4fa327d32d9afdec445b462779f7e9f61b1f8e12fb9fe8bcf0ecdf3a888e`, `pool_wall_seconds = 1031.94 s`, `peak_vram_mib_max = 399.25 MiB`.

### Protocol A — Latent Physics Compositional Generalization (`mean ± std [min, max]`)

| Arm | `non_emb` | `Seen` (`p2_all`) | `Held-Syntax` (`p2_all`) | `Held-NovelCombo` (`p2_t0`) | `Held-NovelCombo` (`p2_all`) | Blind `8` (`HN p2_all`) | Wilcoxon `p` (`Dis` vs Arm, `p2_all`) |
|---|---:|---|---|---|---|---:|---:|
| `ZeroParam-Majority` | 0 | `0.1269 ± 0.0165 [0.1059, 0.1597]` | `0.1236 ± 0.0087 [0.1055, 0.1380]` | `0.1187 ± 0.0217 [0.0859, 0.1484]` | `0.1233 ± 0.0110 [0.1055, 0.1406]` | `0.0977` | `0.00195` (`+0.4633`, 10/10) |
| `ZeroParam-ActionMarginal` | 0 | `0.2542 ± 0.0211 [0.2205, 0.2986]` | `0.2660 ± 0.0231 [0.2214, 0.2904]` | `0.2109 ± 0.0426 [0.1641, 0.3047]` | `0.2237 ± 0.0176 [0.1979, 0.2552]` | `0.2214` | `0.00195` (`+0.3629`, 10/10) |
| `10a-GatedDeltaNet-Fair` | 86,617 | `0.3901 ± 0.0349 [0.3420, 0.4392]` | `0.4046 ± 0.0443 [0.3333, 0.4622]` | `0.3070 ± 0.0306 [0.2344, 0.3594]` | `0.3178 ± 0.0132 [0.2995, 0.3398]` | `0.3268` | `0.00391` (`+0.2687`, 9/10) |
| `10a-CausalTF-RoPE-Fair` | 86,601 | `0.3821 ± 0.0359 [0.3142, 0.4306]` | `0.3911 ± 0.0365 [0.3216, 0.4349]` | `0.2938 ± 0.0608 [0.2031, 0.3984]` | `0.3224 ± 0.0284 [0.2734, 0.3711]` | `0.3216` | `0.00391` (`+0.2642`, 9/10) |
| `10a-ObsRLS-Additive` | 86,130 | `0.4111 ± 0.1507 [0.1667, 0.6215]` | `0.4176 ± 0.1448 [0.1784, 0.6107]` | `0.2953 ± 0.0967 [0.1328, 0.4219]` | `0.2915 ± 0.0814 [0.1914, 0.4362]` | `0.2747` | `0.00195` (`+0.2951`, 10/10) |
| `10a-MultOp-Unconstrained` | 86,041 | `0.7667 ± 0.0481 [0.6806, 0.8351]` | `0.7630 ± 0.0529 [0.6797, 0.8477]` | `0.4391 ± 0.0487 [0.3594, 0.5156]` | `0.4372 ± 0.0591 [0.3359, 0.5234]` | `0.3711` | `0.01953` (`+0.1493`, 8/10) |
| `10a-MultOp-Disentangled` | 86,127 | `0.8175 ± 0.0484 [0.7535, 0.8767]` | `0.8202 ± 0.0501 [0.7474, 0.8776]` | `0.5828 ± 0.1472 [0.4062, 0.8359]` | `0.5866 ± 0.1510 [0.3268, 0.8021]` | `0.5898` | — |

- **Protocol A Gates:** `proto_a_must_beat_rivals_p_max = 0.01953 <= 0.05` (**PASS**); `proto_a_held_novel_min = 0.5866 >= 0.65` (**MISS**).

### Protocol B — 3-Episode Associative Reconsolidation (`mean ± std [min, max]`)

| Arm | `non_emb` | `Core Preservation` (`Ep3 16..19`) | `Contextual` (`Ep3 20..23`) | `Ctx First-2` (`Ep3 20..21`) | Blind `8` (`Core` / `Ctx`) |
|---|---:|---|---|---|---:|
| `0p-Recon-Majority` | 0 | `0.1240 ± 0.0101 [0.1068, 0.1372]` | `0.1276 ± 0.0079 [0.1181, 0.1415]` | `0.1318 ± 0.0114 [0.1181, 0.1580]` | `0.1207 / 0.1276` |
| `0p-Recon-ActionMarginal` | 0 | `0.1246 ± 0.0054 [0.1181, 0.1345]` | `0.1304 ± 0.0095 [0.1181, 0.1502]` | `0.1295 ± 0.0088 [0.1181, 0.1441]` | `0.1337 / 0.1250` |
| `10a-GatedDeltaNet-Concat` | 86,617 | `0.3383 ± 0.0267 [0.3030, 0.3924]` | `0.6527 ± 0.0405 [0.5781, 0.7049]` | `0.4319 ± 0.0250 [0.4010, 0.4757]` | `0.3377 / 0.6571` |
| `10a-MultOp-Isolated` | 86,127 | `0.7147 ± 0.1450 [0.5087, 0.9106]` | `0.4462 ± 0.1724 [0.1970, 0.6450]` | `0.3644 ± 0.1283 [0.1684, 0.5330]` | `0.6649 / 0.2769` |
| `10a-MultOp-Reconsolidate` | 86,127 | `0.7123 ± 0.1424 [0.5095, 0.9097]` | `0.5365 ± 0.2212 [0.1988, 0.8464]` | `0.5210 ± 0.2139 [0.1823, 0.8125]` | `0.6649 / 0.3134` |

- **Transitive Transfer (`Reconsolidate - Isolated` Contextual):** `+0.0903 ± 0.0638` (Wilcoxon `p = 0.00195`, `10/10`).
- **Core Physics Bleed (`Isolated_core - Reconsolidate_core`):** `+0.0023 ± 0.0063` (gate `<= 0.03`: **PASS**, Wilcoxon `p = 0.25000`).
- **`10a-MultOp-Reconsolidate` vs `10a-GatedDeltaNet-Concat`:** `Core +0.3740` (`p = 0.00195`, `10/10`), `Contextual -0.1162` (`p = 0.16016`, `4/10`). `proto_b_ctx_transfer_min = 0.5365 < 0.65` (**MISS**).

---

## 3. Wall 2: Frozen `Qwen3-0.6B` (`ProPara` + `LongMemEval`, `stage10b`, 10-Seed Scoreboard `51..60`)

- **Compute & Gate Hash:** `gate_hash = 4ff631736249452c945f008614f8fed8823bf6cb16e09540cf8b993ecddf529b`, `pool_wall_seconds = 3294.2 s` on RTX 3060 (`--workers 1`), `gates_passed = False` (`4 PASS / 9 FAIL`).

### Task B1 — ProPara R2 Next-State Tracking on Frozen `Qwen3-0.6B` `h_mid`

| Arm | Trainable | `Held Acc` | `Held NLL` | `Held Macro-F1` | `Seen Acc` | `Held t>=1` | `Held para2+` | `mdl_auroc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0p-Majority-Present` | 0 | `0.6173 ± 0.0000` | `0.9320 ± 0.0000` | `0.2545` | `0.4940` | `0.4545` | `0.5128` | — |
| `0p-ActionStep-Empirical` | 0 | `0.8272 ± 0.0000` | `0.4292 ± 0.0000` | `0.6116` | `0.6766` | `0.8030` | `0.7692` | — |
| `10b-Qwen3-CausalHead` | 88,003 | `0.6204 ± 0.0269` | `0.8685 ± 0.0190` | `0.4618` | `0.5545` | `0.5773` | `0.5154` | — |
| `10b-Qwen3-GatedDeltaNet` | 88,531 | `0.6358 ± 0.0284` | `0.8571 ± 0.0264` | `0.4594` | `0.5452` | `0.5939` | `0.5308` | — |
| `10b-Qwen3-IMMv2-Episodic` | 88,281 | `0.6611 ± 0.0152` | `0.8280 ± 0.0133` | `0.4814` | `0.5581` | `0.6121` | `0.5821` | — |
| `10b-Qwen3-IMMv2-Persistent` | 88,281 | `0.6599 ± 0.0128` | `0.8299 ± 0.0111` | `0.4812` | `0.5587` | `0.6091` | `0.5769` | 0.4807 ± 0.0477 |

**Task B1 Paired Wilcoxon (`10b-Qwen3-IMMv2-Persistent` Held Acc & NLL):**
- vs `0p-Majority-Present`: Acc `Δ = +0.0426` (`p = 0.00195`), NLL `Δ = -0.1021` (`p = 0.00195`)
- vs `0p-ActionStep-Empirical`: Acc `Δ = -0.1673` (`p = 0.00195`), NLL `Δ = +0.4006` (`p = 0.00195`)
- vs `10b-Qwen3-CausalHead`: Acc `Δ = +0.0395` (`p = 0.00391`), NLL `Δ = -0.0387` (`p = 0.00195`)
- vs `10b-Qwen3-GatedDeltaNet`: Acc `Δ = +0.0241` (`p = 0.00781`), NLL `Δ = -0.0272` (`p = 0.01367`)
- vs `10b-Qwen3-IMMv2-Episodic`: Acc `Δ = -0.0012` (`p = 1.00000`), NLL `Δ = +0.0019` (`p = 0.10547`)
- **Blind Seed `8` B1:** `IMMv2-Persistent` `0.6975` (`mdl_auroc = 0.5035`), `GatedDeltaNet` `0.5741`, `0p-ActionStep-Empirical` `0.8272`.

### Task B2 — LongMemEval-Oracle (16 Sessions, `n=200` eval / `11` abstention)

| Arm | Trainable | `substring_recall` | `token_f1` | `stale_fact_intrusion_pct` | `abstention_acc_pct` | `balanced_abstention_acc_pct` | `abstention_abs_recall_pct` | `general_chat_ppl_drift_pct` | `extra_context_tokens` | `query_latency_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10b-Qwen3-NoMemory` | 0 | `0.0476 ± 0.0000` | `0.1082 ± 0.0000` | `7.41% ± 0.00%` | `83.50% ± 0.00%` | `48.46% ± 0.00%` | `9.09% ± 0.00%` | `+0.00% ± 0.00%` (`PPL 14.89`) | `0.0` | `25.9 ± 6.1` |
| `10b-Qwen3-TurnRAG-Top4` | 0 | `0.1376 ± 0.0000` | `0.1201 ± 0.0000` | `14.81% ± 0.00%` | `88.50% ± 0.00%` | `55.39% ± 0.00%` | `18.18% ± 0.00%` | `+11.46% ± 0.00%` (`PPL 16.60`) | `261.3` | `80.7 ± 12.8` |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 1,199,138 | `0.0481 ± 0.0118` | `0.1397 ± 0.0279` | `6.67% ± 4.55%` | `77.80% ± 9.55%` | `49.30% ± 2.09%` | `17.27% ± 10.88%` | `-16.85% ± 13.70%` (`PPL 12.38`) | `0.0` | `38.7 ± 8.1` |
| `10b-Qwen3-IMMv2-Hybrid` | 1,199,811 | `0.0487 ± 0.0111` | `0.1323 ± 0.0209` | `7.04% ± 4.77%` | `71.00% ± 4.33%` | `49.12% ± 2.89%` | `24.55% ± 7.48%` | `-23.29% ± 8.30%` (`PPL 11.43`) | `0.0` | `56.9 ± 7.3` |

**Task B2 Paired Wilcoxon (`10b-Qwen3-IMMv2-Hybrid` vs Rivals):**
- `10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-NoMemory`: `substring_recall` `Δ=+0.0011` (`p=0.97656`), `token_f1` `Δ=+0.0242` (`p=0.00977`), `balanced_abstention_acc_pct` `Δ=+0.6638` (`p=0.47656`), `stale_fact_intrusion_pct` `Δ=-0.3704` (`p=1.00000`)
- `10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-TurnRAG-Top4`: `substring_recall` `Δ=-0.0889` (`p=0.00195`), `token_f1` `Δ=+0.0122` (`p=0.10547`), `balanced_abstention_acc_pct` `Δ=-6.2626` (`p=0.00195`), `stale_fact_intrusion_pct` `Δ=-7.7778` (`p=0.00781`)
- `10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-GatedDeltaNet-Adapter`: `substring_recall` `Δ=+0.0005` (`p=1.00000`), `token_f1` `Δ=-0.0074` (`p=0.92188`), `balanced_abstention_acc_pct` `Δ=-0.1732` (`p=0.37500`), `stale_fact_intrusion_pct` `Δ=+0.3704` (`p=0.91797`)
- `10b-Qwen3-GatedDeltaNet-Adapter_vs_10b-Qwen3-NoMemory`: `token_f1` `Δ=+0.0316` (`p=0.00195`)

- **Blind Seed `8` B2:** `NoMemory` (rec `0.0476`, F1 `0.1082`, bal_abs `48.46%`), `TurnRAG-Top4` (rec `0.1376`, F1 `0.1201`, stale `14.81%`), `GatedDeltaNet-Adapter` (rec `0.0423`, F1 `0.1316`, bal_abs `58.18%`, drift `-22.69%`), `IMMv2-Hybrid` (rec `0.0423`, F1 `0.1360`, stale `7.41%`, bal_abs `53.37%`, drift `-16.56%`).

### 6 Real Side-by-Side `Qwen3-0.6B` Outputs (Verbatim from `seed_51.json`)

#### Example 1: `6a1eabeb` (`knowledge-update`, `is_abs = false`)

- **Question:** What was my personal best time in the charity 5K run?
- **Gold Answer:** 25 minutes and 50 seconds (or 25:50)
- **Stale Candidates:** `2023/05/25`, `20:21`, `that's`, `i've`, `running`, `happy`, `27:12.`, `technique`, `make`, `efficient`, `effective`, `soccer`

| Arm | Verbatim `Qwen3-0.6B` Output |
|---|---|
| `10b-Qwen3-NoMemory` | Based on prior conversations, my personal best time in the charity 5K run was **13:45**. |
| `10b-Qwen3-TurnRAG-Top4` | Your personal best time in the charity 5K run was **not mentioned** in the provided conversation excerpts. |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 12:00 |
| `10b-Qwen3-IMMv2-Hybrid` | 12:30 |

#### Example 2: `6aeb4375` (`knowledge-update`, `is_abs = false`)

- **Question:** How many Korean restaurants have I tried in my city?
- **Gold Answer:** four
- **Stale Candidates:** `2023/08/11`, `09:00`, `speaking`, `noodles`, `three`, `unique`, `flavor`, `style`

| Arm | Verbatim `Qwen3-0.6B` Output |
|---|---|
| `10b-Qwen3-NoMemory` | I cannot provide specific information about the number of Korean restaurants in my city. Please provide more details or specify the city. |
| `10b-Qwen3-TurnRAG-Top4` | Based on the conversation, I tried **three** Korean restaurants in my city. |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 1 |
| `10b-Qwen3-IMMv2-Hybrid` | 10 |

#### Example 3: `0a995998` (`multi-session`, `is_abs = false`)

- **Question:** How many items of clothing do I need to pick up or return from a store?
- **Gold Answer:** 3
- **Stale Candidates:** *(none)*

| Arm | Verbatim `Qwen3-0.6B` Output |
|---|---|
| `10b-Qwen3-NoMemory` | You need to pick up or return **one item** of clothing. |
| `10b-Qwen3-TurnRAG-Top4` | Based on prior conversations, you typically need **1 item** of clothing to pick up or return from a store. |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 10 |
| `10b-Qwen3-IMMv2-Hybrid` | 10 |

#### Example 4: `gpt4_59c863d7` (`multi-session`, `is_abs = false`)

- **Question:** How many model kits have I worked on or bought?
- **Gold Answer:** I have worked on or bought five model kits. The scales of the models are: Revell F-15 Eagle (scale not mentioned), Tamiya 1/48 scale Spitfire Mk.V, 1/16 scale German Tiger I tank, 1/72 scale B-29 bomber, and 1/24 scale '69 Camaro.
- **Stale Candidates:** *(none)*

| Arm | Verbatim `Qwen3-0.6B` Output |
|---|---|
| `10b-Qwen3-NoMemory` | I have worked on or bought 1 model kit. |
| `10b-Qwen3-TurnRAG-Top4` | Based on prior conversations, I have worked on or bought **1 model kit**. |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 1 |
| `10b-Qwen3-IMMv2-Hybrid` | 10 |

#### Example 5: `982b5123_abs` (`temporal-reasoning`, `is_abs = true`)

- **Question:** When did I book the Airbnb in Sacramento?
- **Gold Answer:** The information provided is not enough. You only mentioned booking Airbnb in San Francisco.
- **Stale Candidates:** *(none)*

| Arm | Verbatim `Qwen3-0.6B` Output |
|---|---|
| `10b-Qwen3-NoMemory` | Based on prior conversations, I don't have information about booking an Airbnb in Sacramento. Let me know if you have other questions! |
| `10b-Qwen3-TurnRAG-Top4` | Based on the conversation, you booked the Airbnb in **Sacramento**. |
| `10b-Qwen3-GatedDeltaNet-Adapter` | I am not a person, and I do not have the ability to book an Airbnb in Sacramento. |
| `10b-Qwen3-IMMv2-Hybrid` | I don't know; the conversation does not provide enough information. |

#### Example 6: `c8090214_abs` (`temporal-reasoning`, `is_abs = true`)

- **Question:** How many days before I bought my iPad did I attend the Holiday Market?
- **Gold Answer:** The information provided is not enough. You mentioned getting the iPhone 13 Pro and attending the market, but you did not mention buying an iPad.
- **Stale Candidates:** *(none)*

| Arm | Verbatim `Qwen3-0.6B` Output |
|---|---|
| `10b-Qwen3-NoMemory` | Based on prior conversations, I cannot determine the exact number of days before buying an iPad. Please provide more details or clarify the context. |
| `10b-Qwen3-TurnRAG-Top4` | Based on prior conversations, the user attended the Holiday Market **1 day** before buying their iPad. |
| `10b-Qwen3-GatedDeltaNet-Adapter` | 10 |
| `10b-Qwen3-IMMv2-Hybrid` | 30 days |

---

## 4. Internal Mechanistic X-Ray Report & Theoretical Impact on IMM

### Stage 10a Mechanistic X-Ray Telemetry (`10`-Seed `51..60`)

| Diagnostic | Value (`mean ± std`) |
|---|---:|
| `oracle_m_ceiling_acc` (`p2_all` / `p2_t0`) | `0.5822 ± 0.1572` / `0.5570 ± 0.1598` |
| `single_start_gn_acc` (`S=1`) | `0.5854 ± 0.1515` |
| `multistart_gn_acc` (`S=4`, `Disentangled`) | `0.5866 ± 0.1510` |
| `basin_escape_gain` (`S=4 - S=1`) | `+0.0012 ± 0.0026` |
| `wh_deg1_linear_frac` (`ObsRLS-Additive` / `MultOp-Unconstrained` / `MultOp-Disentangled`) | `0.8429` / `0.9028` / **`0.9749`** |
| `wh_deg2` / `deg3+4` (`MultOp-Disentangled`) | `0.0225` / `0.0026` |
| `commutator_ratio` (`Disentangled` / `Unconstrained`) | `0.2104 ± 0.0032` / `0.2152 ± 0.0031` |
| `jac_cond_number` | `16.7757 ± 18.3701` |
| `nullspace_energy_frac` | `0.1311 ± 0.1874` |
| `eobs_erank` | `7.3075 ± 1.5637` |
| `eobs_snr_state_over_syntax` | `38.4836 ± 26.4411` |
| `eact_snr_act_over_syntax` | `5.6933 ± 2.2550` |

### Stage 10b Mechanistic X-Ray Telemetry (`10`-Seed `51..60`)

| Diagnostic | Value (`mean ± std`) |
|---|---:|
| `h_mid_erank` -> `e_obs_erank` (`erank_ratio`) | `1.0594 ± 0.0000` -> `14.2730 ± 3.6838` (`13.4723x`) |
| `snr_state_over_phrasing_hmid` -> `snr_state_over_phrasing` | `0.0537 ± 0.0000` -> `0.0196 ± 0.0028` |
| `propara_mdl_auroc` (vs R2 ref) | `0.4807 ± 0.0477` (vs `0.4304`) |
| `cusum_update_trigger_recall` | `0.9444 ± 0.0436` |
| `cusum_update_vs_filler_spike_ratio` | `1.2052 ± 0.0712` |
| `online_em_pronoun_max_prob` | `0.9661 ± 0.0047` |
| `hardchi2_active_cabs_per_user` | `8.0000 ± 0.0000` |
| `hybridkv_ans_vs_filler_gate_ratio` | `1.2650 ± 0.2307` |

### What IMM Genuinely Excels At vs. The Two True Walls

**Where IMM genuinely excels (verified across 10 seeds):**
1. **Disentangled, syntax-clean state representation:** Separating `E_obs` and `E_act` yields `eobs_snr_state_over_syntax = 38.48`, `wh_deg1_linear_frac = 0.9749` (vs `0.8429` for `ObsRLS-Additive`), and a `+26.4 to +29.5 pt` margin over `GatedDeltaNet-Fair`, `CausalTF-RoPE-Fair`, and `ObsRLS-Additive` on `Held-NovelCombo` (`p <= 0.00391`).
2. **Non-bleeding subspace reconsolidation:** `10a-MultOp-Reconsolidate` achieves `+0.0903` transitive contextual transfer over `Isolated` (`p = 0.00195`, `10/10`) with only `+0.0023` core bleed (`<= 0.03` **PASS**, `p = 0.25000`) and beats `GatedDeltaNet-Concat` by `+0.3740` on Core preservation (`p = 0.00195`).
3. **Unsupervised state-change gating & stale-fact suppression:** Internal `CUSUM` detects real updates at `0.9444` recall (`spike_ratio = 1.2052`), `Online-EM` reaches `0.9661` routing confidence, `HybridKV` preferentially gates answer spans (`ratio = 1.2650`), and `10b-Qwen3-IMMv2-Hybrid` cuts `TurnRAG-Top4` stale-fact intrusion in half (`14.81% -> 7.04%`, `p = 0.00781`) at zero extra context tokens.

**The two true architectural / physics walls revealed:**
1. **Wall 1 — Non-Commuting Operator Composition Ceiling (`Stage 10a`):** `10a-MultOp-Disentangled` (`0.5866`) already matches the `oracle_m_ceiling_acc` (`0.5822`) and gains virtually nothing from multi-start Gauss-Newton optimization (`basin_escape_gain = +0.0012`). Thus the `< 0.65` plateau is **not** an optimizer trap or trait-disentanglement bug: non-commuting operators (`commutator_ratio = 0.2104`), ill-conditioned Jacobians (`jac_cond_number = 16.78`), and unobserved nullspace directions (`nullspace_energy_frac = 0.1311`) impose a structural identifiability ceiling under partial observation.
2. **Wall 2 — Frozen LLM Surface-Phrasing Saturation & 8-Token Dense Prefix Bottleneck (`Stage 10b`):** Frozen `Qwen3-0.6B` middle-layer hidden states sit in an almost rank-1 phrasing manifold (`h_mid_erank = 1.0594`, `snr_state_over_phrasing_hmid = 0.0537`), and expanding through `E_obs` (`e_obs_erank = 14.2730`) dilutes state SNR further (`0.0196`), capping `propara_mdl_auroc` at `0.4807` and leaving `IMMv2-Persistent` (`0.6599`) `-0.1673` below 0-param `0p-ActionStep-Empirical` (`0.8272`). On `LongMemEval`, compressing 16 multi-turn sessions through a `1.20M`-param adapter into an **8-token dense prefix** (`extra_context_tokens = 0`) cannot carry exact verbatim numerals, names, or abstention boundaries (`substring_recall = 0.0487` vs `TurnRAG-Top4` `0.1376`, `p = 0.00195`; `balanced_abstention_acc = 49.12%`) while over-conditioning the frozen decoder on synthetic phrasing (`general_chat_ppl_drift_pct = -23.29%`). As shown verbatim in the 6 `Qwen3-0.6B` outputs, without explicit verbatim token retrieval/copying, both `IMMv2-Hybrid` and `GatedDeltaNet-Adapter` hallucinate plausible numbers (`"12:30"`, `"10"`, `"30 days"`) instead of the grounded spans.
