# GeometryTokenizer scale loops (toward GloVe cover)

Overall: **`SCALE_LOOPS_BREAK_WITH_MAP`** — collapse found and mapped; fixed packing reaches **400k words PASS**.

Word source: `words_alpha.txt` (~370k) + pad to 400k. Assignment v1: hash → \((c,s)\).

## Results curve

| Tier | V | C×S | d | σ / ε | fac hit | µs/tok | cat MB | Gates |
|------|---|-----|---|-------|---------|--------|--------|-------|
| **S1 naive 50k** | 50k | 65 536 | 64 | 0.35 / 0.05 | **0.27** | ~14 | 17 | **FAIL** |
| S2 fixed 50k | 50k | 8 192 | 128 | 0.12 / 0.02 | **1.00** | ~1.4 | 4 | PASS |
| S2 fixed 150k | 150k | 16 384 | 128 | 0.10 / 0.02 | **1.00** | ~3 | 8 | PASS |
| **S3 fixed 400k** | 400k | 32 768 | 128 | 0.08 / 0.015 | **1.00** | ~8 | 17 | **PASS** |
| S3 stress dense 400k | 400k | **524 288** | 128 | 0.35 / 0.05 | **0.14** | ~26 | 268 | **FAIL** |

Adversarial gates (unknown reject, shuffle-label dead, factorized/catalog agree when applicable) included per tier.

## Where it breaks

**Not at vocab size.** 400k words is fine if address packing is sane.

**Breaks when compose lattice is too dense / σ too fat** relative to noise:
- S1: 50k words but **65k addresses** + large σ → noisy compose encode hit ~27%.
- S3 stress: 400k words + **524k addresses** + large σ → hit ~14%.

**Works when:** fewer addresses (more words/drawer), larger \(d\), smaller σ & ε. Then GloVe-sized **coverage** round-trips at ~8 µs/token.

## Time / space concern

| Resource | Concern | Notes |
|----------|---------|--------|
| Build time | **Low** | 50k ~0.1s; 400k ~0.5s |
| Encode | **Low** | 1–8 µs/tok fixed path; ~26 µs even when dense |
| μ+σ RAM | **Low** | ~1 MB at 400k fixed |
| Catalog RAM | **Low–mod** | ~17 MB fixed; **268 MB** if you materialize dense CS (optional) |
| Python `dict` lexicon | **Moderate** | Process RSS climbed to multi‑GB in this runner (allocator + dict objects). Production should mmap id tables — lean math is still tens of MB |

## Limitations (honest)
- v1 **hash** assignment ≠ WordNet semantics (drawers are random, not synsets).
- ~30k of 400k were synthetic pads (list had ~370k alphas).
- Dense CS collapse is geometry, not “English is impossible.”
- RSS numbers here are noisy/cumulative; trust μ/σ/catalog byte counts for math footprint.

Artifact: `public/data/experiment_geometry_tokenizer_scale_loops.json`
