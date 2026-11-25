# Context-conditioned law-k (IMM-24)

**Overall: `PASS`.** Winner: **icl_demos**. Gauge honesty verify: **VERIFIED**. Hole closed (context channel): **true** via ICL demos (not unlabeled-only).

Mode bits banned at test for all open arms. Emphasized clean arm: **ICL demos only** (no unlabeled requirement).

## Headline — clean ICL-demos-only

| | k_acc | t1 path | t4 path |
|--|------:|--------:|--------:|
| **icl_demos** (mode banned) | **0.849** | **0.889** | **0.902** |
| query_only (chance) | 0.197 | 0.255 | 0.348 |
| mode_bits (oracle control, not open-k) | 1.000 | 1.000 | 1.000 |

Fresh seed 7: icl_demos k_acc **0.857**.

## All arms

| Arm | Verdict | k_acc | t1 path | t4 path | wrong_law | zero_k | shuffle_k | noise_demo |
|-----|:-------:|------:|--------:|--------:|----------:|-------:|----------:|-----------:|
| **icl_demos** | **PASS** | **0.849** | **0.889** | **0.902** | 0.062 | 0.220 | 0.192 | 0.192 |
| unlabeled_ctx | FAIL | 0.344 | 0.474 | 0.585 | 0.106 | 0.178 | 0.186 | — |
| demos_unlabeled | PASS | 0.837 | 0.903 | 0.924 | 0.107 | 0.221 | 0.215 | 0.200 |
| query_only (expect ~chance) | PASS | 0.197 | 0.255 | 0.348 | 0.083 | 0.188 | 0.206 | — |
| mode_bits (expect 1.0, not open-k) | PASS | 1.000 | 1.000 | 1.000 | 0.090 | 0.191 | 1.000† | — |

† Geometry shuffle with mode kept → k=1.0 (oracle channel).

Shared: oracle_t1=**1.0**; μ/σ frozen; chance≈0.20; `mode_bits_at_test=false` on open arms.

## Gates (pre-registered)
ICL-class (icl_demos, demos_unlabeled): k/t1/t4 ≥0.80/0.80/0.70; wrong≤0.25; zero/shuffle/noise ≤0.35.
Unlabeled: k/t1/t4 ≥0.50/0.50/0.40; traps ≤0.35/0.25.
Controls: query_only_k≤0.35; mode_bits_k≥0.95 + `is_open_k=false`.
Shared: oracle_t1≥0.90; open arms mode-bits banned at test.

## Adversarial (fresh seed 7 / attack 11)
| Trap | Result | Numbers |
|------|:------:|---------|
| ICL zero / noise demos → chance | pass | 0.205 / 0.207 |
| ICL mismatch tracks demo law | pass | demo 0.820 / gold 0.053 |
| ICL cross-law demo dies | pass | 0.059 |
| ICL wrong-law path dies | pass | 0.105 |
| unlabeled zero/shuffle → chance | pass | ≤0.22 |
| query_only chance | pass | 0.201 |
| mode noise/blank + mode | oracle | k=1.0 |
| fresh open ICL PASS | pass | k=0.857 |

## Reading
**Clean ICL demos alone recover k** (k≈0.85, path t1/t4≈0.89/0.90) with mode bits banned — far above query-only chance (~0.20). Mode-bits remain an oracle side-channel (k=1.0). Unlabeled-only stays below open gates (~0.34). demos+unlabeled also PASS but does not beat clean ICL demos on k_acc.

## Artifacts
- `public/data/experiment_context_conditioned_k.json`
- `public/data/verify_context_conditioned_k.json`
- `python/experiment_context_conditioned_k.py`
- `python/verify_context_conditioned_k.py`
