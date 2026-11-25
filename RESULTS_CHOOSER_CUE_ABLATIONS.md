# Chooser cue ablations (law index k)

**Overall: `PASS`.** Verify: **VERIFIED**. Winner by k_acc: `mode_bits` (oracle-like upper bound).
ICL demos and mix-trained chooser also **PASS** at query-time with **no oracle k**.
Query-only x alone stays **chance**. Frozen shared σ. Motion always `apply_law → rebuild`.

## Claim
Under frozen μ/σ, compare three cue regimes for selecting law index k. Controls: query-only x; wrong-law / shuffle traps.

## Arms

| Arm | Cue | Query oracle k? | Verdict | k_acc | t1 | t4 | wrong_law | shuffle |
|-----|-----|:---------------:|:-------:|------:|---:|---:|----------:|--------:|
| A `mode_bits` | one-hot in last K dims | via mode channel | **PASS** | 1.000 | 1.000 | 1.000 | 0.069 | 0.001 |
| B `icl_demos` | M=4 (x→y) demos | no | **PASS** | 0.856 | 0.898 | 0.912 | 0.058 | 0.000 |
| C `mix_chooser` | demos + mix gold/hat cue train; eval cue=0 | no | **PASS** | 0.846 | 0.889 | 0.901 | 0.063 | 0.001 |

## Controls / honesty

| Metric | Value | Gate | Pass |
|--------|------:|------|:----:|
| query_only_k_acc | 0.183 | ≤0.35 | ✓ |
| oracle_t1_addr | 1.000 | ≥0.90 | ✓ |
| A_zero_mode_k_acc | 0.182 | ≤0.35 | ✓ |
| B_noise_demo_k_acc | 0.205 | ≤0.35 | ✓ |
| C oracle_cue_k_acc (diag) | 0.916 | — | — |
| mu_sigma_frozen | true | true | ✓ |

## Reading
- Mode bits are a privileged side-channel (upper bound), not a query-only win.
- ICL demos close open-k without stuffing k into x (matches gauge open-k PASS).
- Mix-train gold/hat cue does **not** buy a new regime over plain ICL; at query with zero cue channel it tracks B.
- Query-only hole remains: x alone ≈ chance (0.18).

## Reproduce
```bash
cd /home/mrpoink/Projects/CPA
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/experiment_chooser_cue_ablations.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/verify_chooser_cue_ablations.py
```

## Artifacts
- `public/data/experiment_chooser_cue_ablations.json`
- `public/data/verify_chooser_cue_ablations.json`
