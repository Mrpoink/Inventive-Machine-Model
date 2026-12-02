---
cursor:
  subagentId: "bc-eef67785-fc02-5c7b-a475-5b96b7df09b0"
---

# Stage 2b paired head-to-head

Paired compare of **2b-TwoViewCoupled**, **2b-TwoViewDetached**, **Unfactored-85k**, and **Causal TF-85k** on the PR #74 non-multiset world under `random_distractor` train. No retraining. Numbers from Worker A ([PR #82](https://github.com/Mrpoink/Inventive-Machine-Model/pull/82)) and Worker B ([PR #81](https://github.com/Mrpoink/Inventive-Machine-Model/pull/81)). Seeds 51–60. Written 2026-12-02, America/Indianapolis.

**Matched metrics only.** Never subtract Causal TF hard-next from IMM current-clause role. Causal soft primary / step-2 are its own 16-way softmax P(true next), not the IMM law softmax — marked † and not used as an IMM primary delta.

`public_beat_claim=false`. `is_general_model=false`. Soft talk: do not merge.

## Sources and compute

| Arm | Source | Verdict | GPU wall-clock | Device |
|---|---|---|---:|---|
| 2b-TwoViewCoupled | PR #82 / `stage2b-twoview-*` | **PARTIAL** (winner) | **2815 s** (~47 min) | RTX 5070 (`CUDA_VISIBLE_DEVICES=0`) |
| 2b-TwoViewDetached | PR #82 / `stage2b-twoview-*` | **PARTIAL** | same pool | same |
| Unfactored-85k | PR #81 / `stage2b-baselines-*` | **REPORT** | **1226 s** (~20.4 min) | RTX 3060 (`CUDA_VISIBLE_DEVICES=1`) |
| Causal TF-85k | PR #81 / `stage2b-baselines-*` | **REPORT** | same pool | same |

Gate hash TwoView `1c0193f3…c8adc5`. Gate hash baselines `aea408c6…dfce095`. Basin τ = 0.0975. Torch `2.15.0+cu132`, CUDA `13.2`, `max_workers=4`. Machine: BigDaddysUbuntuMachine.

### Flags

| Flag | Coupled | Detached | Unfactored | Causal TF |
|---|---|---|---|---|
| Gate 0 | SURVIVE 10/10 | SURVIVE 10/10 | escape 10/10 | escape 9/10 |
| Stage-2 guardrails | SURVIVE | SURVIVE | n/a (baseline) | n/a |
| **Binding Gate** | **SURVIVE** | **SURVIVE** | — | — |
| **Gate C (held far birth)** | **FAIL** (0.781) | **FAIL** (0.606) | — | — |
| Spike / single-token | PASS (0.013 / 0.038) | FAIL (0.192 / 0.500) | — | — |
| Scramble | PARTIAL | PARTIAL | PASS 3 / PARTIAL 7 | PASS 7 / PARTIAL 3 |
| Independent prior FLAG | PR #78 fixed_distractor TwoView SURVIVE; verify FLAG on random/adv MOD | same lineage | — | — |

## Hard-next (steps 1–3) and Step-2 hard-next

Pooled means, seeds 51–60. Higher is better.

| Regime | Metric | Coupled | Detached | Unfactored | Causal TF |
|---|---|---:|---:|---:|---:|
| fixed | hard-next | 0.581 | 0.515 | 0.364 | 0.452 |
| fixed | Step-2 hard-next | 0.650 | 0.561 | 0.401 | 0.457 |
| **random** | **hard-next** | **0.583** | **0.518** | **0.357** | **0.453** |
| **random** | **Step-2 hard-next** | **0.646** | **0.565** | **0.392** | **0.460** |
| adversarial | hard-next | 0.544 | 0.496 | 0.351 | 0.443 |
| adversarial | Step-2 hard-next | 0.605 | 0.542 | 0.382 | 0.444 |

### Deltas vs Causal TF-85k on random (matched hard-next family)

| Arm | Δ hard-next | Δ Step-2 hard-next |
|---|---:|---:|
| **Coupled (winner)** | **+0.130** | **+0.187** |
| Detached | +0.065 | +0.106 |

## 16-way NLL (steps 1–3) and Step-2 NLL

Lower is better. Same distance-softmax instrument for TwoView* and Unfactored; Causal uses its own next-token NLL on the 16-way vocab.

| Regime | Metric | Coupled | Detached | Unfactored | Causal TF |
|---|---|---:|---:|---:|---:|
| fixed | NLL | 1.322 | 1.488 | 1.873 | 3.143 |
| fixed | NLL Step 2 | 1.246 | 1.494 | 1.971 | 3.298 |
| **random** | **NLL** | **1.330** | **1.495** | **1.908** | **3.113** |
| **random** | **NLL Step 2** | **1.266** | **1.504** | **2.030** | **3.269** |
| adversarial | NLL | 1.463 | 1.574 | 1.974 | 3.178 |
| adversarial | NLL Step 2 | 1.467 | 1.636 | 2.111 | 3.362 |

### Deltas vs Causal TF-85k on random (NLL; negative = sharper)

| Arm | Δ NLL | Δ NLL Step 2 |
|---|---:|---:|
| **Coupled** | **−1.783** | **−2.003** |
| Detached | −1.618 | −1.765 |

## Role / IMM calibrated primary & Step 2 (TwoView* vs Unfactored only)

IMM law-softmax instruments. Causal TF soft mass is † only — do not subtract TF hard-next from IMM role.

| Regime | Metric | Coupled | Detached | Unfactored | Causal TF † |
|---|---|---:|---:|---:|---:|
| fixed | role | 0.856 | 0.780 | 0.558 | — |
| fixed | primary | 0.613 | 0.554 | 0.383 | 0.430† |
| fixed | step-2 | 0.696 | 0.626 | 0.422 | 0.438† |
| **random** | **role** | **0.858** | **0.778** | **0.554** | — |
| **random** | **primary** | **0.616** | **0.555** | **0.380** | 0.431† |
| **random** | **step-2** | **0.698** | **0.625** | **0.418** | 0.440† |
| adversarial | role | 0.832 | 0.758 | 0.548 | — |
| adversarial | primary | 0.579 | 0.531 | 0.374 | 0.422† |
| adversarial | step-2 | 0.662 | 0.605 | 0.414 | 0.427† |

## Adversarial Role\|MOD / hard-next\|MOD

| Arm | Role\|MOD | hard-next\|MOD | Notes |
|---|---:|---:|---|
| Coupled | **0.801** | — | Binding SURVIVE; adv MOD gap 0.046; fixed−adv role 0.024 |
| Detached | **0.735** | — | Binding SURVIVE; adv MOD gap 0.035; fixed−adv role 0.022 |
| Unfactored | 0.541 | — | Role\|MOD on adversarial held |
| Causal TF | — | 0.452 | hard-next\|MOD only (no IMM role) |

## Paired 10-seed diffs (51–60) — Detached vs baselines on random

Descriptive Wilcoxon signed-rank, two-sided, zeros dropped, exact sign-enumeration over absolute ranks (n≤10). Diff = Detached − baseline. Positive hard-next / role / primary favors Detached; negative NLL favors Detached.

### Detached − Causal TF-85k

| Metric | Mean Δ | Per-seed Δ (51…60) | W | p (descriptive) |
|---|---:|---|---:|---:|
| hard-next | +0.065 | +0.035, −0.092, +0.018, −0.152, +0.229, +0.273, −0.055, +0.204, +0.159, +0.036 | 15 | 0.232 |
| Step-2 hard-next | +0.106 | +0.080, −0.104, +0.074, −0.144, +0.319, +0.395, −0.063, +0.265, +0.206, +0.028 | 13 | 0.160 |
| 16-way NLL | **−1.618** | −1.233, −0.016, −0.989, +0.196, −1.981, −2.150, −1.166, −4.214, −1.949, −2.678 | 2 | **0.006** |

### Detached − Unfactored-85k

| Metric | Mean Δ | Per-seed Δ (51…60) | W | p (descriptive) |
|---|---:|---|---:|---:|
| role | **+0.225** | +0.301, +0.118, +0.166, +0.164, +0.249, +0.413, +0.323, +0.147, +0.371, −0.004 | 1 | **0.004** |
| hard-next | **+0.161** | +0.221, +0.070, +0.106, +0.111, +0.229, +0.315, +0.265, +0.124, +0.189, −0.018 | 1 | **0.004** |
| primary | **+0.175** | +0.240, +0.071, +0.130, +0.130, +0.235, +0.323, +0.277, +0.132, +0.238, −0.025 | 1 | **0.004** |

## Read

- Winner arm remains **Coupled** (PARTIAL): Binding SURVIVE under adversarial MOD, cleaner Gate-C false-positives than Detached, but **Gate C FAIL** on held far birth (0.781 < 0.95).
- On matched hard-next / Step-2 hard-next / 16-way NLL, both TwoView arms beat Causal TF-85k on the random surface; Coupled’s margins are larger (+0.130 / +0.187 hard; −1.783 NLL).
- Detached vs Unfactored role / hard-next / primary paired edges are large and descriptively significant (p≈0.004); Detached vs Causal hard-next / Step-2 hard-next are not (p≈0.16–0.23), while NLL is (p≈0.006).
- This is not a public beat and not a general model.

## Links

- TwoView verdict / numbers: `docs/stage2b-twoview-verdict.md`, `docs/stage2b-twoview-numbers.json` — [PR #82](https://github.com/Mrpoink/Inventive-Machine-Model/pull/82)
- Baselines verdict / numbers: `docs/stage2b-baselines-verdict.md`, `docs/stage2b-baselines-numbers.json` — [PR #81](https://github.com/Mrpoink/Inventive-Machine-Model/pull/81)
- Prior TwoView SURVIVE + MOD FLAG: `docs/stage2-twoview-outlier-verdict.md`, `docs/stage2-twoview-outlier-independent-verify.md` — PR #78
- Prior fixed-regime baselines: `docs/stage2-pr74-baselines-verdict.md` — PR #79
