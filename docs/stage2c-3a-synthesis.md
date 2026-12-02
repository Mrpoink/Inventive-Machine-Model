---
cursor:
  subagentId: "bc-3eb97239-788e-5fe5-b6d1-5a90b9654b82"
---

# Stage 2c + 3a master synthesis (corrected Causal TF)

Zero retraining. Numbers locked from store JSONs. `public_beat_claim=false`. `is_general_model=false`. Soft talk: do not merge. Written 2026-12-02, America/Indianapolis. Machine: BigDaddysUbuntuMachine.

**Errata — Causal TF anchor.** Workers A/B loaded `stage2b-baselines-numbers.json` **blind seed 8** Causal TF (`hard_next=0.5765`, `nll=1.9909`) into `locked_anchors` / `anchors` instead of the 10-seed pooled `random_distractor` mean. Verified 51–60 arrays from `regimes.random_distractor.causal_tf`:

| Metric | Blind seed 8 (wrong) | Pooled 51–60 (correct) |
|---|---:|---:|
| hard-next | 0.5765 | **0.4529** |
| Step-2 hard-next | (blind path) | **0.4596** |
| 16-way NLL | 1.9909 | **3.1126** |

All deltas / Wilcoxon below use the **corrected 10-seed pool**. Worker-reported “vs Causal TF” deltas in knockout verdicts are superseded here.

K3/K5 deep audit: `docs/stage2c-k3-k5-audit.md` → **`VALID_ARCHITECTURAL_COLLAPSE`**.

---

## Sources / GPU wall-clock / peak VRAM

| Worker / PR | Arm set | Device | Wall-clock | Peak VRAM |
|---|---|---|---:|---:|
| [PR #82](https://github.com/Mrpoink/Inventive-Machine-Model/pull/82) | Coupled (locked) | RTX 5070 (`CVD=0`) | **2815 s** (~47 min) | not logged |
| [PR #81](https://github.com/Mrpoink/Inventive-Machine-Model/pull/81) | Unf / Causal TF (locked) | RTX 3060 (`CVD=1`) | **1226 s** (~20 min) | not logged |
| [PR #86](https://github.com/Mrpoink/Inventive-Machine-Model/pull/86) Worker A | K1 / K2 / K5 | RTX 5070 (`CVD=0`), `max_workers=5` | **3317 s** (~55 min) | **123.4 MiB** |
| [PR #87](https://github.com/Mrpoink/Inventive-Machine-Model/pull/87) Worker B | K3 / K4 | RTX 3060 (`CVD=1`), `max_workers=3` | **15093 s** (~4.19 h) | **123.4 MiB** |
| [PR #85](https://github.com/Mrpoink/Inventive-Machine-Model/pull/85) Worker C | Stage 3a ProPara | RTX 3060 (`CVD=1`), `max_workers=2` | pool **3409 s** (~57 min); total wall **6669 s** | **1.03 GB** |

Torch `2.15.0+cu132`, CUDA `13.2`. Basin τ = 0.0975 (Stage 2c).

---

## Table 1 — PR #74 Crutch Knockout Scorecard

Matched surface = held `random_distractor` unless noted. Adv hard-next = adversarial regime overall (IMM arms did not log hard-next\|MOD splits; Causal TF reports hard-next\|MOD). Role-from-μ/σ / inter / birth / spike are IMM-only (— for baselines).

| Metric | Coupled | K1 | K2 | K3 | K4 | K5 | Unf-85k | Causal TF (corr.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard-next | **0.583** | 0.564 | 0.569 | 0.072 | 0.567 | 0.063 | 0.357 | **0.453** |
| Step-2 hard-next | **0.646** | 0.615 | 0.632 | 0.074 | 0.630 | 0.062 | 0.392 | **0.460** |
| 16-way NLL | **1.330** | 1.354 | 1.321 | 13.75 | 1.317 | 18.04 | 1.908 | **3.113** |
| Adv hard-next | 0.544 | 0.529 | 0.543 | 0.074 | 0.533 | 0.065 | 0.351 | 0.443 |
| Adv hard-next\|MOD | — | — | — | — | — | — | — | **0.452** |
| role-from-μ | 0.070 | 0.069 | 0.107 | 0.070 | 0.074 | 0.100 | 0.352 | — |
| role-from-σ | 0.975 | 0.978 | 0.952 | **0.137** | 0.970 | **0.258** | — | — |
| inter | 0.030 | 0.003 | **0.453** | 0.003 | 0.010 | 0.183 | 0.108 | — |
| far birth | 0.781 | 0.763 | **0.000** | 0.831 | 0.813 | **0.000** | — | — |
| spike | 0.013 | **0.704** | 0.000 | 0.008 | 0.000 | 0.000 | — | — |
| Overall gate | PARTIAL | PARTIAL | PARTIAL | **FAIL** | PARTIAL | **FAIL** | REPORT | REPORT |

### Paired 10-seed Wilcoxon (descriptive; zeros dropped; exact)

Diff = arm − baseline. Corrected Causal TF pool.

| Arm | vs Coupled hard Δ / p | vs Coupled NLL Δ / p | vs TF hard Δ / p | vs TF NLL Δ / p |
|---|---:|---:|---:|---:|
| K1 | −0.021 / 0.250 | +0.024 / 0.770 | **+0.111 / 0.020** | **−1.759 / 0.002** |
| K2 | −0.014 / 0.641 | −0.009 / 0.625 | **+0.116 / 0.010** | **−1.792 / 0.002** |
| K3 | **−0.510 / 0.002** | **+12.42 / 0.002** | **−0.380 / 0.002** | **+10.64 / 0.002** |
| K4 | −0.016 / 0.084 | −0.013 / 0.770 | **+0.114 / 0.010** | **−1.796 / 0.002** |
| K5 | **−0.520 / 0.002** | **+16.71 / 0.002** | **−0.390 / 0.002** | **+14.93 / 0.002** |

### Crutch Verdict (K1–K4) + K5 root cause

| Knockout | Crutch removed | Verdict | One-line read |
|---|---|---|---|
| **K1** | curated μ∅ negatives | **LOAD-BEARING** | Role/hard-next/Binding survive; Gate C spike/single-token/expletive explode (spike **0.704**). Null rejection needs curated negatives. |
| **K2** | oracle syn-OOV / subject_idx | **LOAD-BEARING** | Far birth → **0**; inter **0.453** fails guardrails. Binding still holds. |
| **K3** | current-clause role CE / GT σ-ring | **LOAD-BEARING** | Role 0.086; Gate 0 FAIL; NLL 13.75. Audit: `VALID_ARCHITECTURAL_COLLAPSE` (ring eval vs NextRoleHead train; role-from-σ 0.137 ≪ BoW 0.25). future_peek = seed-58 flake, not leak. |
| **K4** | frozen ortho/QR M | **REDUNDANT** | Role/hard/NLL ≈ Coupled (Wilcoxon vs Coupled hard p=0.084, NLL p=0.77). Binding SURVIVE. Gate C still FAIL (birth 0.81); free M Gram off-diag mean 0.093 / max 0.994, rank 24. |
| **K5** | all four crutches | **LOAD-BEARING** | Collapse: role 0.050; hard 0.063; NLL 18.04. Autopsy flags: MOD distractor gap 10/10; μ-collapse / trunk-entanglement / σ-transition bars did not fire (inter 0.183, role-from-μ 0.10, role-from-σ 0.258 with hard 0.063). Same train/eval head mismatch as K3; train+held ring-NLL both catastrophic. |

---

## Table 2 — Stage 3a Real-World ProPara Scorecard

Winner arm: **Unfactored** (SURVIVE). IMM-AllCrutches PARTIAL (Gate C birth 0.0). CausalTF SURVIVE. Dataset SHA `86c3dc61…`; `dataset_fallback=false`. PR [#85](https://github.com/Mrpoink/Inventive-Machine-Model/pull/85).

| Slice | IMM Acc / Macro-F1 / NLL | Unfactored Acc / F1 / NLL | CausalTF Acc / F1 / NLL |
|---|---|---|---|
| **Overall** | 0.366 / 0.222 / 2.469 | **0.448 / 0.249 / 1.834** | 0.404 / 0.218 / 3.058 |
| Seen | 0.438 / 0.248 / 1.642 | **0.469 / 0.259 / 1.538** | 0.407 / 0.223 / 2.979 |
| Held | 0.219 / 0.137 / 4.175 | **0.407 / 0.227 / 2.443** | 0.396 / 0.197 / 3.222 |
| Multi-Entity | 0.371 / 0.225 / 2.616 | **0.443 / 0.247 / 1.840** | 0.393 / 0.215 / 2.964 |
| Single-Entity | 0.356 / 0.212 / 2.145 | **0.459 / 0.246 / 1.821** | 0.427 / 0.219 / 3.266 |
| Active (C/M/D) | 0.332 / 0.187 / 2.702 | **0.424 / 0.221 / 1.964** | 0.353 / 0.181 / 3.518 |

### Paired Wilcoxon (overall Acc / Macro-F1 / NLL; seeds 51–60)

| Contrast | Acc Δ / p | Macro-F1 Δ / p | NLL Δ / p |
|---|---:|---:|---:|
| IMM − Unfactored | **−0.082 / 0.006** | **−0.027 / 0.010** | +0.635 / 0.065 |
| IMM − CausalTF | **−0.037 / 0.002** | +0.004 / 0.557 | **−0.589 / 0.010** |
| Unfactored − CausalTF | **+0.045 / 0.014** | **+0.032 / 0.002** | **−1.225 / 0.004** |

Held Acc: IMM−Unf **−0.188 / p=0.010**; IMM−TF **−0.177 / p=0.002**. Multi Acc: IMM−Unf **−0.072 / p=0.006**.

### IMM geometry probes (pooled)

| Probe | Value |
|---|---:|
| role-from-μ ridge | 0.693 |
| state-from-μ ridge | 0.567 |
| entity-from-σ ridge | 0.294 |
| inter held state-from-μ | 0.081 |
| r⊥ AUROC held vs absent | **0.537** |
| nearest-cabinet AUROC held vs absent | **0.559** |
| Gate C birth / FP | **0.000 / 0.000** |

---

## Read

1. On the PR #74 world, **direct current-clause role CE (K3) and the full crutch stack (K5) are load-bearing** for ring-aligned SplitTrunk. K4 ortho lock is **redundant** for matched hard-next. K1/K2 are load-bearing for Gate C hygiene / birth.
2. Corrected vs Causal TF: K1/K2/K4 still beat TF on hard-next (p≤0.02) and NLL (p=0.002). K3/K5 lose badly on both.
3. On ProPara, **Unfactored wins** overall and on held/multi; IMM-AllCrutches trails and fails Gate C birth. Not a public beat; not a general model.

## Links

- Synthesis inputs: `docs/stage2b-twoview-numbers.json`, `docs/stage2b-baselines-numbers.json`, `docs/stage2c-knockouts-a-numbers.json`, `docs/stage2c-knockouts-b-numbers.json`, `docs/stage3a-realworld-numbers.json`
- Audit: `docs/stage2c-k3-k5-audit.md`
- PRs: [#81](https://github.com/Mrpoink/Inventive-Machine-Model/pull/81), [#82](https://github.com/Mrpoink/Inventive-Machine-Model/pull/82), [#85](https://github.com/Mrpoink/Inventive-Machine-Model/pull/85), [#86](https://github.com/Mrpoink/Inventive-Machine-Model/pull/86), [#87](https://github.com/Mrpoink/Inventive-Machine-Model/pull/87)
