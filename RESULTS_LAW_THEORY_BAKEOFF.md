# Law theory bake-off (IMM-35)

**Overall: `PASS`.** Primary winner (raw k_acc): **fewer_typed_laws**. Baseline `discrete_bank_text_icl`: `PASS` (near-tie). Adversarial verify: **VERIFIED**.

Mode bits banned at test for open arms. Alternatives: fewer typed laws, soft mix→snap, ring delta→snap vs discrete bank + text traj ICL. Fresh seed 7 flips to discrete bank; lift-over-chance also favors FULL bank.

## Winner table

| Arm | Role | Verdict | k_acc | t1 | t4 | wrong_law | zero_k | shuffle_k |
|-----|------|:-------:|------:|---:|---:|----------:|-------:|----------:|
| **fewer_typed_laws** | stay/±1/mirror/hypernym + text ICL | PASS | 0.892 | 0.928 | 0.942 | 0.128 | 0.242 | 0.235 |
| soft_mix_snap | soft mix over L → snap | FAIL | 0.202 | 0.326 | 0.475 | 0.137 | 0.199 | 0.209 |
| ring_delta_snap | ring Δ then snap | FAIL | 0.201 | 0.311 | 0.396 | 0.086 | 0.200 | 0.204 |
| discrete_bank_text_icl | FULL discrete bank + text traj ICL | PASS | 0.886 | 0.914 | 0.928 | 0.077 | 0.202 | 0.191 |
| query_only | chance control | PASS | 0.187 | 0.255 | 0.371 | 0.071 | 0.188 | 0.172 |
| mode_bits | oracle (`is_open_k=false`) | PASS | 1.000 | 1.000 | 1.000 | 0.067 | 0.171 | 1.000 |

Shared: oracle_t1=1.000; μ/σ frozen=True; chance_full≈0.20; chance_fewer≈0.25.

## Reading

**`fewer_typed_laws` leads raw k** (0.892 vs discrete 0.886) on an easier 4-way bank — near-tie, not durable. Soft mix / ring-Δ stay ~chance. Lift-over-chance and fresh seed 7 favor FULL discrete bank + text traj ICL. Mode bits remain oracle (not open-k).

## Artifacts
- `public/data/experiment_law_theory_bakeoff.json`
- `public/data/verify_law_theory_bakeoff.json`
- `python/experiment_law_theory_bakeoff.py`
- `python/verify_law_theory_bakeoff.py`
