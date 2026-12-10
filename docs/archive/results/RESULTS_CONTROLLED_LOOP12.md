# Loop 12 — Toy English + graded confidence + ICL

Overall: **`ENGLISH_RT_PASS+GRADED_CONF_OK+ICL_PASS`**

## English (Path A, toy lexicon — not Wiki)
Compose lattice only; words in drawers; encode word→addr, decode compose→addr→canonical word.

| Gate | Score |
|------|-------|
| EN → addr | **~0.96** |
| addr → EN (via addr decode) | **1.0** |
| EN round-trip | **~0.96** |
| Catalog NN identity | 1.0 |

**Works in implementation** for this toy lexicon. Not a claim about open English / Wiki.

## Graded confidence (vs hard “I don’t know”)
Duck-only ConfidentMoE:

| | Hard coverage | Soft weighted cos |
|--|---------------|-------------------|
| Ducks (mode-0) | **1.0** (answers) | high |
| Gorillas (mode-1) | **0.0** (withholds) | **~0.02** |

Not only a binary refuse: soft score stays near zero on gorillas (no fake partial credit), while ducks stay fully answered. So it behaves like **calibrated withholding**, not a single canned “I cannot answer” string — though hard thresholding can still implement abstain.

## In-context learning
Meta-trained attention middle; **query mode cue masked** so support must carry the map. Eval on held mode-1:

| Context | cos |
|---------|-----|
| Duck supports | ~0.04 |
| Gorilla supports | **~0.94** |
| Wrong-recompute supports | ~0.05 |
| Noise supports | ~0.24 |

ICL unlock is real and label-sensitive (adversarial gates pass). Requires meta-training to *use* demos; not free on a duck-only MLP.
