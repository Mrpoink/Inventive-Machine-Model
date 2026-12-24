# IMM v1.38 Stage-E (`16,384`-BPE General Mixture) & `D5_v3` Fair Code-SFT Progress Atlas

**Snapshot UTC:** `2026-12-18T17:20:33.649762+00:00` | **Queue State:** `DONE: 172`, `FAILED: 0`, `RUNNING: 1` (`D5_v3 s102/s103` `9/18` done), `QUEUED: 3` (`XL_10M GDN`, `XL_10M CausalTF`, `E2 full_3arm`), `HOLD_AFTER_STAGE_D: 9` (`E1_confirm_20x` locked).

---

## 1. Stage E1-Anchor `M_1M` (`16,384`-BPE, `20M` Tokens, `12/12` Complete — All 3 Arms + Bit-Exact Repeats)

Matched `1.0M` non-embedding parameters trained on the identical zero-contamination general mixture (`Web-Edu + Code + Math + Chat`, `20,004,864` tokens, `0` overlap hits across `212,005,597` corpus tokens). Every arm passed `s101_repeat` with **`0.000000` exact max absolute diff**.

| Metric | `IMM-PureLM` (`999,942` params, `40,276 B` O(1)) | `GatedDeltaNet-Fair-LM` (`1,000,016` params, `40,960 B` O(1)) | `CausalTF-RoPE-Fair-LM` (`999,936` params, O(T) KV) | `IMM` vs Best Rival |
| :--- | :---: | :---: | :---: | :---: |
| **`val_mixed` PPL** (lower better) | **`185.66 +/- 1.36`** | `255.29 +/- 3.35` | `252.04 +/- 2.62` | **`-26.3%`** |
| **`test_web_edu` PPL** | **`179.76 +/- 1.73`** | `246.41 +/- 1.63` | `243.70 +/- 2.56` | **`-26.2%`** |
| **`test_code` PPL** | **`88.56 +/- 1.26`** | `121.42 +/- 0.22` | `114.13 +/- 4.41` | **`-22.4%`** |
| **`test_math` PPL** | **`54.73 +/- 1.36`** | `86.73 +/- 0.87` | `83.01 +/- 4.89` | **`-34.1%`** |
| **`test_chat` PPL** | **`95.69 +/- 0.61`** | `144.51 +/- 1.65` | `140.19 +/- 2.95` | **`-31.7%`** |
| **`BLiMP` Macro Acc (`67k` pairs)** | `59.05% +/- 0.75%` | **`59.40% +/- 0.61%`** | `57.81% +/- 0.78%` | `-0.35` pts vs `GDN` / `+1.24` vs `TF` |
| **`PIQA` Acc Norm (`1,838` ex)** | **`52.85% +/- 0.19%`** | `51.76% +/- 0.79%` | `51.85% +/- 0.66%` | **`+1.00` pts** |
| **`PIQA` Tok-Norm** | **`55.17% +/- 0.38%`** | `52.29% +/- 1.01%` | `53.59% +/- 0.11%` | **`+1.58` pts** |
| **`ARC-Easy` Acc Norm (`2,376` ex)** | **`28.93% +/- 0.61%`** | `26.96% +/- 0.21%` | `28.04% +/- 0.23%` | **`+0.88` pts** |
| **`LAMBADA` Final-Token PPL** | **`932.30 +/- 20.88`** | `2405.46 +/- 48.42` | `1953.95 +/- 247.08` | **`2.10x` lower** |
| **`LAMBADA` Exact Match (`5,153` ex)** | **`0.175%`** | `0.000%` | `0.006%` | **`+0.169` pts** |
| **`s101_repeat` Max Abs Diff** | **`0.000000`** | **`0.000000`** | **`0.000000`** | Bit-exact (`3/3` arms) |

---

## 2. `IMM-PureLM` Stage-E Scaling Trajectory: `M_1M (20M)` -> `XL_10M (50M)` -> `XL_10M (200M)`

`e1_anchor_XL10M_IMM-PureLM_s101` (`10,000,198` non-emb params, `83,624 B` O(1) state, `o1_byte_diff = 0`, `15.201h`) and `stage_e2__IMM_XL10M_full200M_eval` (`21.8m`) are complete (`XL_10M GDN` and `XL_10M CausalTF` comparative baselines queued next).

| Benchmark / Probe | `M_1M` (`20M` tok, `N=3`) | `XL_10M` (`50M` tok, `25%`) | **`XL_10M` (`200M` tok, `100%`)** |
| :--- | :---: | :---: | :---: |
| **`val_mixed` PPL** | `185.66` | `100.27` | **`65.55`** (`-64.7%`) |
| **`test_web_edu` PPL** | `179.76` | `96.53` | **`62.85`** |
| **`test_code` PPL** | `88.56` | `38.10` | **`24.21`** |
| **`test_math` PPL** | `54.73` | `22.02` | **`13.21`** |
| **`test_chat` PPL** | `95.69` | `43.09` | **`25.60`** |
| **`BLiMP` Macro Acc** | `59.05%` | `62.20%` | **`64.80%`** |
| **`PIQA` Acc Norm / Tok-Norm** | `52.85% / 55.17%` | `55.28% / —` | **`56.47% / 57.45%`** |
| **`ARC-Easy` Acc Norm** | `28.93%` | `30.93%` | **`30.60%`** |
| **`LAMBADA` EM / Final-Tok PPL** | `0.175%` / `932.3` | `1.436%` / — | **`3.978%`** (`22.7x`) / **`89.99`** |
| **ICL Greedy EM (`0/1/4/16`-shot)** | — | `44.4% / 33.3% / 44.4% / 33.3%` | **`22.2% / 33.3% / 44.4% / 44.4%`** (monotonic) |
| **`SPD8` Abstention AUROC (`trace(Sigma)` / Entropy / Comb)** | `0.938` / `0.562` / — | `1.000 / 0.500 / 0.500` | **`1.000 / 1.000 / 1.000`** |
| **`16k`-Vocab Code-SFT (`1536 / 3072` st, `max_gen=320`)** | AST `46.4% / 47.9%`, `pass@1=0%` | AST `34.4% / 26.6%`, `pass@1=0%` | AST **`48.4% / 53.1%`** (`63.3%` short), fgt `+9.9% / +9.0%`, `pass@1=0%` |

---

## 3. `D5_v3` Fair Multi-Epoch Code-SFT (`XXL_30M`, `max_gen_tokens = 320`, Unfiltered `N = 64`)

Completed `s101` across all 3 arms (`9/9` budgets) and `IMM-PureLM` across all 3 seeds (`s101..s103`). **`code_pass_at_1 = 0.0%`** across every completed arm, seed, and budget (shared `30M`-scale / `395`-example SFT ceiling).

| Arm (`Seed`) | `384` st (`AST` / `P3_AST` / `fgt`) | `1,536` st (`AST` / `P3_AST` / `fgt`) | `3,072` st (`AST` / `P3_AST` / `fgt`) |
| :--- | :---: | :---: | :---: |
| **`IMM-PureLM` (`s101`)** | `23.4%` / `58.3%` (`+5.9%` fgt) | `43.8%` / `100.0%` (`+7.7%` fgt) | **`65.6%` / `100.0%` (`+6.4%` fgt)** |
| **`GatedDeltaNet-Fair-LM` (`s101`)** | `29.7%` / `0.0%` (`+4.7%` fgt) | `60.9%` / `100.0%` (`+5.3%` fgt) | `48.4%` / `58.3%` (`+3.3%` fgt) |
| **`CausalTF-RoPE-Fair-LM` (`s101`)** | `12.5%` / `0.0%` (`+3.7%` fgt) | `20.3%` / `0.0%` (`+4.1%` fgt) | `14.1%` / `0.0%` (`+1.9%` fgt) |
| **`IMM-PureLM` (`s102`)** | **`89.1%` / `25.0%` (`+3.7%` fgt)** | `51.6%` / `100.0%` (`+5.9%` fgt) | `34.4%` / `66.7%` (`+4.8%` fgt) |
| **`IMM-PureLM` (`s103`)** | `34.4%` / `83.3%` (`+8.8%` fgt) | `62.5%` / `100.0%` (`+10.0%` fgt) | `59.4%` / `91.7%` (`+8.5%` fgt) |
| **`GatedDeltaNet-Fair-LM` (`s102`)** | `50.0%` / `100.0%` (`+3.3%` fgt) | `45.3%` / `0.0%` (`+4.3%` fgt) | `32.8%` / `58.3%` (`+2.7%` fgt) |

- **`IMM-PureLM` `XXL_30M` 3-Seed Mean (`s101..s103`):** `384` st `49.0%` AST (`55.6%` `P3`), `1,536` st `52.6%` AST (**`100.0%` `P3` across all 3 seeds**), `3,072` st **`53.1%` AST** (`86.1%` `P3`), all within the `<= 15%` `PG-19` forgetting gate.

---

---

## 4. `IMM-Only` Stage-E Confirmatory Closeout (`XL_10M IMM-PureLM`, `3` Seeds `s101..s103` + `0.0` `s101_repeat`)

Completed `2026-12-20` (`DONE: 179`, `FAILED: 0`, `HOLD_COMPARATIVES: 8`). Exact bit-level determinism verified after `200,007,680` tokens (`s101` vs `s101_repeat` max abs diff = **`0.000000`**).

| Metric (`XL_10M IMM-PureLM`, `83,624 B` O(1)) | `s101` | `s102` | `s103` | **3-Seed Mean +/- SD (`ddof=1`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`val_mixed` PPL** | `65.55` | `66.76` | `66.27` | **`66.20 +/- 0.61`** |
| **`test_code` PPL** | `24.21` | `24.93` | `24.72` | **`24.62 +/- 0.37`** |
| **`test_math` PPL** | `13.21` | `13.31` | `13.56` | **`13.36 +/- 0.18`** |
| **`BLiMP` Macro Acc** | `64.80%` | `64.34%` | `63.34%` | **`64.16% +/- 0.74%`** |
| **`PIQA` Acc Norm** | `56.47%` | `56.20%` | `55.22%` | **`55.97% +/- 0.66%`** |
| **`ARC-Easy` Acc Norm** | `30.60%` | `32.95%` | `32.58%` | **`32.04% +/- 1.27%`** |
| **`LAMBADA` EM / Tok PPL** | `3.978%` / `89.99` | `4.308%` / `90.24` | `3.241%` / `101.41` | **`3.842% +/- 0.546%`** / **`93.88`** |

---

## Model Signatures
| Role | Actual Runtime Model |
| :--- | :--- |
| Orchestrator & Atlas Author | `Gemini 4 Neon` |
| Stage-E1/E2 & `D5_v3` Runners | `Gemini 4 Flash` |
| `Gate V1` & Blinded `Gate V2` Pre-Launch Verifiers | `Gemini 4 Pro` |
