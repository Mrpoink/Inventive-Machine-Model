# Semantics Path A → Path B

**Verified: `PATH_AB_VERIFIED`** (`PATH_A_PASS`, `PATH_B_HELPS`)

## Path A — push co-occur / lexicon labeling (compose \(x\) fixed)

| Arm | related-pair gap |
|-----|------------------|
| structured / random | 0.018 / 0.006 |
| pmi_1st_wiki | −0.022 |
| pmi_2nd_wiki (prior) | 0.037 |
| pmi_2nd_bigcorp (wiki+AG) | 0.053 |
| pmi_2nd_wide (win=15) | 0.074 |
| wordnet_syn | 0.227 |
| **hybrid_wn_pmi2** | **0.240** |
| glove_cluster (contrast) | 0.228 |

Best unsupervised/lexicon push: **`hybrid_wn_pmi2`**. Bigger corpus + wider window help modestly; WordNet synonym edges are the big jump. Still compose-\(x\), RT=1.0.

## Path B — bootstrap best semantics + motion + mix emit

| Lattice | sem gap | emit@\(\hat y\) | emit@0 |
|---------|---------|-----------------|--------|
| structured | 0.018 | 0.642 | ~0 |
| best Path A (hybrid) | 0.230 | **0.680** | ~0 |
| glove_cluster | 0.234 | 0.635 | ~0 |
| **pair_buckets** | **0.714** | 0.638 | ~0 |

Bootstrap **helps semantics a lot** and **does not break** motion/mix-emit (ablations still die; \(\hat y\) emit stays ~0.64–0.68). Pair-supervised is the strongest semantic clothing; hybrid WordNet+PMI is the best non-pair push and even slightly lifts emit.

## Where this leaves us
- Path A: labeling can be pushed — lexicon > second-order co-occur > raw PMI.
- Path B: imported semantics + existing geometry stack **stacks cleanly**.
- Still not a general model: fluency / open generation / unsupervised semantics without lexicon remain open.
