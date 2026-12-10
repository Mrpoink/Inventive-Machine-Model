# Open-English walks: all / half / half+ICL vs Transformer

Overall: **`OPEN_ENGLISH_WALKS_PASS`** → adversarial re-check **`OPEN_ENGLISH_WALKS_VERIFIED`** (`VERIFY_OPEN_ENGLISH_WALKS.md`)

Open lexicon (~20k, freq-first + structured prefix/length → \((c,s)\)), 8 linear walks, GeometryTokenizer compose states.

## Held-walk embedding cosine (mean, 2 seeds)

| Arm | Seen walks | **Held walks** | Overall |
|-----|------------|----------------|---------|
| **All walks** (train every walk) | ~0.87 | **~0.87** | ~0.87 |
| **Half walks** (no ICL) | ~0.91* | **~0.06** | ~0.49 |
| **Half + closed-form ICL** | ~0.91* | **~0.80** | ~0.85 |
| Transformer (all-walk train) | — | — | emb ~0.10 / tok ~0.28 |
| Transformer (half-walk train) | — | emb ~0.00 / tok ~0.00 | — |

\*seen cos taken from half-trained middle on seen split.

## Does this match the hoped pattern?
Yes:
- All ≫ half on held (**Δ ~0.81**)
- Half+ICL ≫ half on held (**Δ ~0.73**)
- All vs half+ICL on held is **small (Δ ~0.08)** — not night/day
- ICL noise demos dead; shuffle middle dead; assignment RT = 1.0
- Inference-time register alone does **not** unlock held walks (~0.08); register + closed-form ICL does (~0.80)

## Transformer note
Same world, standard tiny Transformer next-token + emb head. It does **not** recover walk geometry here (emb cos ~0.10 even with all walks). Fair baseline: architecture without the compose/ICL inductive bias loses on this metric. (Context was single-token step; still a standard TF stack.)

Artifact: `public/data/experiment_open_english_walks_compare.json`
