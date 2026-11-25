# English harness: fixed law-bank next-idea dynamics

**Verdict: `VERIFIED`** (fresh-seed verify also `VERIFIED`)

**`continuity_with_published`: false** (n_vocab=8000 vs open-walks 20k) → **`public_beat_claim`: false**. No public beat claimed.

## Claim
Freeze μ/σ on open-English GeometryTokenizer. Next-idea step = chooser picks a bank law → rebuild \(x'=\mu_c+\sigma_{s'}\). Eval address + registered canonical word. Free EmbMiddle is control, not a win.

## Laws
`plus1`, `plus3`, `mirror`, `synonym_stay`, `hypernym_move` (pair-parent).

## Mean results (2 seeds)

| metric | mode | attn | free |
|--------|-----:|-----:|-----:|
| duck t1 addr | 1.000 | 1.000 | 0.276 |
| duck t4 addr | 1.000 | 1.000 | 0.004 |
| gorilla addr | 1.000 | 1.000 | 0.232 |
| held drawer | 1.000 | 1.000 | — |
| duck t1 word | 1.000 | 1.000 | 0.286 |
| zero | 0.000 | 0.001 | — |
| shuffle | 0.007 | 0.004 | — |
| wrong_law | 0.000 | 0.000 | — |
| synonym / hypernym | 1.000 | 1.000 | — |

Open-walks baseline (reference only): all_held≈0.873, half_held≈0.064, half_icl_held≈0.797 — different task; not a race.

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_english_law_bank_dynamics.py --n-seeds 2
PYTHONPATH=python python3 python/verify_english_law_bank_dynamics.py
```

Artifacts:
- `public/data/experiment_english_law_bank_dynamics.json`
- `public/data/verify_english_law_bank_dynamics.json`
