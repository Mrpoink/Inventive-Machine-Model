# Adversarial: walks `all_held` +0.017 — leak or real?

**Verdict: `LEAK`**

- **`public_beat_claim`: false** (unchanged)
- Birth invent stays **`VERIFIED`** (independent of walks bump)

## One-line cause

Published walks `all_held` bit-matches fair TF `geom.emb_cos`; a true 12k/25ep rerun stably sits ~+0.017 while fair-budget (10k/20ep) recovers the published number — comparison artifact, not a real beat.

## Attacks

| # | Attack | Result |
|---|--------|--------|
| 1 | Recompute deltas from suite JSON | Only `walks_all_held_cos` flagged (`+0.0172`); all fair metrics Δ=0 |
| 2 | Fresh open-walks @ published walks budget (12k/25ep, 2 seeds) | `all_held=0.8898` — bit-matches prior public rerun; bump **reproduces** |
| 3a | Fair budget (10k/20ep) | `all_held=0.8726` — **exact recover** of published walks headline |
| 3b | Seeds 2–3 mean | still above published (~0.895) |
| 3c | Reduced vocab 8k / no words_20k / scrambled wordlist | bump does not vanish; shuffle-y still dead (~0.067) |
| 4 | Code-path / published harness | Per-seed published walks held floats **≡** fair all_sup `geom.emb_cos`; walks code still defaults 12k/25ep |
| 5 | Birth recompute + fresh seed 3 | still **VERIFIED**; independent of walks |

## Numbers

| Arm | `all_held` | vs published 0.8726 |
|-----|----------:|--------------------:|
| Fresh 12k/25ep (seeds 0–1) | 0.8898 | +0.0172 |
| Fair budget 10k/20ep | 0.8726 | 0 |
| Seeds 0–3 mean | 0.8922 | +0.0196 |
| Vocab 8k | 0.8974 | +0.0248 |
| No words_20k prefer | 0.9192 | +0.0467 |
| Scrambled wordlist | 0.9116 | +0.0390 |

## Reading

The “improvement” is harness drift vs what was stored as the published walks headline. That headline was aligned with (or copied from) the fair geom emb_cos arm at 10k/20ep. Continuity reruns at the documented walks budget correctly get ~0.89; calling that a beat is a leak. No public beat claim.

## Artifacts

- `public/data/adversarial_verify_walks_all_held_leak.json`
- `public/data/adversarial_walks_fresh_published_budget.json`
- `public/data/adversarial_walks_fair_budget.json`
- `public/data/adversarial_walks_seeds_0to3.json`
- `public/data/adversarial_walks_reduced_vocab.json`
- `public/data/adversarial_walks_no_words20k.json`
- `public/data/adversarial_walks_scrambled_wordlist.json`

## Reproduce

```bash
PYTHONPATH=python python3 python/adversarial_verify_walks_all_held_leak.py
```
