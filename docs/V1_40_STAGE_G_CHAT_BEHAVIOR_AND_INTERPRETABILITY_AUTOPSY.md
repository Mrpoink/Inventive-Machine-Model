# IMM v1.40 Stage G — Chat Behavioral & Mechanistic Autopsy (`XL_10M`)

> **Execution Scope:** 100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), strictly read-only on all checkpoints (`v1.39` base, `v1.38` Chat-SFT, `v1.40` Zero-Crutch Chat-SFT), `friday_default.pt`, and `Stage D` / `Stage E` corpora; `zero_grad_enforced: true`, strict IEEE FP32 (`allow_tf32=False`), zero AST scaffold/crutch violations.
> **Artifacts:** [stage_g_chat_autopsy.py](../python/imm_v1_40_zero_crutch/stage_g_chat_autopsy.py) | [test_stage_g_chat_autopsy.py](../tests/test_stage_g_chat_autopsy.py) | [stage_g_chat_autopsy_report.json](../public/data/v1_40_zero_crutch/stage_g_chat_autopsy_report.json) | Full JSON: `outputs/stage_g/stage_g_chat_autopsy_full.json` (`250,907 B`, zero home-dir path leaks).

---

## 1. Executive Anomaly Autopsy & Pre-`H_150M`-SFT Fixes

| Observed Anomaly | Root Mechanism (Verified via `G1..G6`) | Pre-`H_150M`-SFT Fix |
| :--- | :--- | :--- |
| **`"Lenin"` (`T1.1`)** | `Stage D` has only `1` `"who are you"` hit across `800` train rows (archival PG19 row 593 in `system_adherence`, `0` persona-identity rows; `48.0%` Dolly / `52.0%` rigid templates). `Stage E` `train.bin` replay has `30` `"Lenin"` hits per 10M tokens; at `T1.1`, `SwiGLU_FFN` (`diff_push=+4.234`) lifts `'ĠL'` into Top-4 (`p=0.055`), sampled at `Temp=0.7`. | Add `>=5%` self-identity & open multi-turn persona QA turns without `System: Begin every assistant message with '[BETA] '.`. |
| **`"Refactoredx(self, body)"` (`T1.2`)** | `run_zero_crutch_v_plus_1_sft` injects `96` synthetic `"Refactored <ident>..."` code turns (`16.2%` of `592` SFT episodes) + `Stage E` code replay; after single-token `T1.1`, `L0_delta` (`diff_push=+1.956`) switches to code-function completion. | Gate code-refactor drills behind explicit fenced code blocks or explicit code user prompts. |
| **`"Brandon is at the observatory."` (`T1.3`)** | `Stage D` `fact_overwrite_multiturn` + `system_adherence` location fillers have low Shannon entropy (`3.5951` bits across `18` places; top slots `atelier/pavilion/observatory/rotunda/scriptorium/conservatory`, `160` each); `"is at the"` appears `940x` in `Stage D`. | Expand entity/location diversity (`> 6` bits) and separate `P3` state drills from open conversational greetings. |
| **`"Updated: Gender is now at the observatory."` (`T1.8`)** | `"I am Brandon"` triggers `Stage D`'s `"Updated: <Key> is now <Value>."` template (`312` hits), while `"Gender"` appears `75x` in sampled `Stage E` `train.bin`. At `T1.8` (`'ĠG'` vs `'ĠBr'`), `L1_SPD8` favors `'Brandon'` (`diff_push=-2.682`), while `SwiGLU_FFN` (`+1.372`) + `L0_rot` (`+0.334`) + `Temp=0.7` emit `'ĠG'`. | Require explicit `Update: <key>=<val>` syntax for `P3` overwrite triggers. |
| **`"[BETA] Brandhand"` (`T1.9`)** | BPE splits `"Brandon"` as `['ĠBr', 'andon']` (`3981, 7503`) vs `" Brandhand"` as `['ĠBr', 'and', 'hand']` (`3981, 408, 5810`). Prior `T1.6` (`"Bras is a brand"`) primes `L0 S_delta`, so after `'ĠBr'` (`T1.9b`), `'and'` (`p=0.4091`, rank 1) crushes `'andon'` (`p=0.0013`, rank 25). After `'Brand'`, `SwiGLU_FFN` (`+7.021`) already pushes `'hand'` (`7.8685`, rank 19->18) over `'on'` (`4.8790`, rank 169->166) pre-penalty. | Replace flat `Rep-Pen=1.2` with count-scaled frequency penalty + 4-gram repeat block; add multi-turn user-name recall SFT rows. |
| **`"Growing ... A lot of money"` (`T2.1`, `T2.2`)** | Unsystem-prompted Turn 1 at `Temp=0` defaults to `Stage E` `web_edu` prior (`L1_SPD8` `diff_push=+3.086` for `'ĠG'`), and `L0 S_delta` high-$\tau$ head (`head 4`, $\tau \approx 19.3$ tok, `||S_delta||_F=16.33`) locks onto self-generated `"a lot of money"`. | Raise `p_l0_reset` (`0.10 -> 0.25`) at `User:` boundaries and damp high-$\tau$ `S_delta` loops during generation. |
| **`"bat-shaped bat-shaped..."` (`T3.3`)** | Flat `Rep-Pen=1.2` only scales single token IDs in `seen[-64:]`, leaving multi-token/hyphenated subword cycles (`bat`, `-`, `shaped`) unblocked (`cf_t3` counterfactual confirms `flat_rep_1.2` loops while `freq_pen_4gram_block` breaks the loop immediately). | Deploy `freq_pen_4gram_block` in `chat_session_cli` + add compound-noun QA SFT turns. |
| **`mean_write_gate: 0.0000`** | **100% telemetry bug** in `chat_session_cli._run_v140_chat_turn` (hardcodes `"mean_write_gate": 0.0`). Actual `L1` `a_t` ranges in `[0.4266, 0.6245]` across `T1`, `b_open` mean is `+0.9483`, and `tr(Sigma_b)` varies dynamically in `[6.4897, 8.0501]`. | Report `float(model.layers[0]._last_a_mean.item())` in `_run_v140_chat_turn`. |
| **`total_minted_tokens: 0`** | `chat_session_cli` only invokes `BirthHead` when `--mint-term` is passed manually, and `birth_gate_proj.bias = -1.9908` keeps `g_birth` in `[0.0957, 0.1877]` (`0.0%` `> 0.5` across `T1`). | Wire `g_birth > threshold` auto-minting in CLI and supervise `birth_gate_proj` on novel entities during SFT. |

---

## 2. Probe Summaries (`G1..G6`)

### `G1` — Template, Special-Token & Session Audit
- **Training vs. CLI mismatch:** `Stage D` prepends `System: ...\n` on every row (`80/800` rows instruct `"Begin every assistant message with '[BETA] '."`), whereas `chat_session_cli` starts Turn 1 directly with `[BOS_ID] + encode("User: <msg>\nAssistant:")`. `30%` `Stage E` replay feeds contiguous 512-tok `train.bin` spans without `BOS_ID` or `(L0, L1)` resets.
- **Special tokens:** `SEP_ID=4` in `imm_v1_40_zero_crutch` maps to `<USER>` in `tokenizer_1_38_bpe16k.json`. `[ALPHA]` and `[BETA]` are **not** single special tokens (`[BETA]` -> `[69, 44, 7077, 43, 71]`; `" [BETA]"` -> `[740, 44, 7077, 43, 71]`).
- **Counterfactual Turn 1 wrappers (`v1.40`, `Temp=0`):**
  - `raw_cli_wrapper`: `'Ġ['` rank `162` (`p=0.000459`), generates `"Growing is one of the most important ways you can..."`
  - `sft_system_beta`: `'Ġ['` rank `1` (`p=0.981922`), generates `"[BETA] Noted: Elena is at the atel..."`
  - `sft_system_default`: `'Ġ['` rank `248` (`p=0.000247`), generates `"Acknowledged."`
- **`friday_default.pt`:** `schema=imm_v1_40_session_v1`, `arm=IMM-PureLM-v1.40-WarmV139`, `turn_count=3`, `total_tokens=228`, `o1_state_bytes=88232`, `history` matches `T3` Turns 1–3, with non-zero `conv_ring`, `s_rot`, `s_delta`, and `L1` tensors (contaminates Turn 1 only if resumed without `--reset`).

### `G2` — `Stage D` vs. `Stage E` Corpus Attribution (10M sampled `train.bin` + full `Stage D` / `test_*.bin`)
- **Persona Coverage Gap (`Stage D` train, `n=800`):** `48.0%` (`384`) `conversational_dolly_multiturn`, `52.0%` (`416`) rigid synthetic schemas; `"who are you"` = `1` hit (PG19 archival excerpt row `593` in `system_adherence`, `0` persona-identity rows), `"how are you"` = `0`, `"what do you like"` = `0`, `"I am <Name>"` outside `P3` = `0`.
- **Slot Entropies (`Stage D`):** `<Entity> is at the <Location>`: `20` entities (`3.9143` bits), `18` locations (`3.5951` bits). `Updated: <Key> is now <Value>`: `20` keys (`3.9143` bits), `18` values (`3.5951` bits).
- **Attribution highlights:** `[BETA]` (`2,480` `Stage D` / `0` `Stage E`), `Acknowledged` (`7,904` / `1`), `Updated:` (`312` / `12` train + `1` test), `is at the` (`940` / `71` + `6`), `observatory` (`335` / `20` + `2`), `Gender` (`0` / `75`), `Lenin` (`6` / `30` + `3`), `Refactored` (`96` synthetic `SFT` / `0` `Stage E`), `opacity` (`0` / `14` + `15`).

### `G3` — Warm-Transfer & Weight Overwrite Forensics (`v1.39 Base -> v1.40 SFT`)
- **Load mapping:** `116` of `119` `v1.39` keys transferred cleanly after stripping `3` F13 buffers (`_stationary_ema_steps`, `stationary_mean_l0`, `stationary_mean_srot`); `4` new `BirthHead`/`birth_gate_proj` keys initialized. `V140ZeroCrutchWarmV139` retains `IMMDualSpeedTokenLayerV138` (`layers.0.*`) and extracts `L_b` via `cholesky_ex(lam_T)`.
- **$O(1)$ state bytes:** `83,624 B` (`v1.39`) -> `88,232 B` (`v1.40`) = `+4,608 B` (`3 * 384 * 4 B` for `h_l1_last`, `h_l0_last`, `h_stem_last`).
- **Organ relative Frobenius drift:** `L0_rot` (`0.1686`), `L0_delta` (`0.1593`), `ln_f` (`0.1328`), `L1_SPD8` (`0.0613`), `wte_lm_head` (`0.0473`), `SwiGLU_FFN` (`0.0454`), `stem` (`0.0377`), `L0_fusion` (`0.0373`).

### `G4` — Exact Linearized LayerNorm DLA & Organ Patching (`additivity_max_abs_err = 4.94e-6`, `8/8` pass)

| Fork ID | Emitted vs. Expected | Actual Diff | Top Positive / Primary Organ Pushes (`diff_push`) |
| :--- | :--- | :---: | :--- |
| `T1.1` | `'ĠL'` (`Lenin`) vs `'Ġ['` (`[BETA]`) | `+4.7867` | `SwiGLU_FFN` `+4.234`, `L0_delta` `+1.589`, `L1_SPD8` `-0.754` (`ln_f_bias` `+0.174`) |
| `T1.2` | `'ĠRe'` (`Refactoredx`) vs `'ĠI'` | `+2.4500` | `L0_delta` `+1.956`, `L1_SPD8` `+1.305`, `SwiGLU_FFN` `-1.411` |
| `T1.3` | `'Ġobserv'` vs `<EOS>` | `+5.8706` | `token_emb` `+2.836`, `L0_rot` `+2.671`, `SwiGLU_FFN` `+1.777` |
| `T1.6` | `'as'` (`Bras`) vs `'andon'` | `+5.3397` | `ln_f_bias` `+2.361`, `SwiGLU_FFN` `+1.847`, `L1_SPD8` `+1.842` |
| `T1.7` | `'ĠA'` (`Acknowledged`) vs `'ĠBr'` | `+2.4810` | `SwiGLU_FFN` `+1.647`, `L1_SPD8` `+1.278`, `L0_rot` `-1.135` |
| `T1.8` | `'ĠG'` (`Gender`) vs `'ĠBr'` | `-0.4066` | `L1_SPD8` `-2.682` (favors `'Brandon'`), `SwiGLU_FFN` `+1.372` |
| `T1.9` | `'hand'` vs `'on'` (after `Brand`) | `+2.9895` | `SwiGLU_FFN` `+7.021`, `L1_SPD8` `-1.625`, `ln_f_bias` `-1.308` |
| `T2.1` | `'ĠG'` (`Growing`) vs `'ĠI'` | `+2.6211` | `L1_SPD8` `+3.086`, `SwiGLU_FFN` `-2.056`, `L0_delta` `+1.283` |

- **Isolated Cross-Checkpoint Organ Patching ($\Delta\text{logit\_diff}$):**
  - `v139_L0_delta` (delta-only `o_proj` column slice): `T1.1` `-4.1919`, `T1.7` `+3.7961`, `T1.8` `-1.7973`, `T1.9` `-1.0718`.
  - `v139_L1` / `v138_L1`: `T1.8` `+4.0669` / `+5.6876` (confirming `v1.40` `L1` strengthened `'Brandon'` recall over both `v1.39` and `v1.38`).

### `G5` — `L0 S_delta` Attractors & `Rep-Pen` Subword Distortion
- **`T1.9` `S_delta` spectrum:** Slow head `4` ($\tau = 19.33$ tok) carries `||S_delta||_F = 16.3258`, $\sigma_1 = 9.1193$ (`r1_conc = 0.312`); fast heads `0..2` ($\tau \in [1.21, 1.71]$ tok) show high rank-1 concentration (`0.728..0.816`).
- **`T1.9` `Rep-Pen=1.2` audit at exact `"Brand"` boundary (`seen` includes `['ĠBr', 'and']`):**
  - At `"[BETA] Br"`: `'and'` (`408`) is rank `1` (`15.7144`, `p=0.4091`) vs `'andon'` (`7503`) rank `25` (`9.9819`, `p=0.0013`).
  - At `"[BETA] Brand"` (per-turn / cumulative): `'hand'` (`5810`, `in_seen=False`) stays `7.8685` (`p: 0.011558 -> 0.012377 / 0.013719`, rank `19 -> 18`), `'on'` (`279`, `in_seen=False`) stays `4.8790` (`p: 0.000582 -> 0.000623 / 0.000690`, rank `169 -> 166 / 164`), `'and'` (`408`, `in_seen=True`) drops `1.8244 -> 1.5203`. Thus `S_delta` + `SwiGLU_FFN`—not `Rep-Pen=1.2`—caused `"Brandhand"`.
- **Counterfactuals:** `T3.3` `flat_rep_1.2` emits `"A bat-shaped bat-shaped..."`; `freq_pen_4gram_block` immediately breaks the loop (`"A bat-and is a bat, spanned..."`).

### `G6` — `L1` Write-Gate & `BirthHead` Causal Autopsy
- **`L1` Telemetry:** `chat_session_cli` hardcodes `"mean_write_gate": 0.0` while actual `a_t` is `[0.4266, 0.6245]` and `tr(Sigma_b)` varies dynamically across `T1` (`6.4897..8.0501`).
- **Causal Write-Gate Rescue (`T1` Turn 3 `Delta_b_open`):**
  - `baseline` -> Turn 9 `'ĠBr'` rank `2` (`logit=14.2086`, `p=0.1775`)
  - `delta_b_+4.0` -> Turn 9 `'ĠBr'` **rank `1`** (`logit=14.4544`, `p=0.2228`)
  - `restore_v139_l1` -> Turn 9 `'ĠBr'` drops to rank `3` (`logit=12.8712`, `p=0.0515`).

---

## Model Signatures
- `Gemini 4 Flash` | `Gemini 4 Pro` | `Gemini 4 Neon`
