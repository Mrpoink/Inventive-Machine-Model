# Phase 0→1 real-data ablation — in progress

Protocol: [`PHASE0_REAL_ABLATION.md`](PHASE0_REAL_ABLATION.md)

## Early smoke (S0–S4 only, V=800)

| Stage | Result |
|-------|--------|
| **S0** WikiText next = emb 1-NN? | **FAIL** nn1≈0.010, median rank≈101, MRR≈0.05 |
| S1 codebook on GloVe | OK cov≈0.49, recon≪random |
| S2 encode round-trip | OK recover≈0.26 ≫ chance |
| S3 address bigram | mild signal (addr_bi≈0.23 > tok_bi≈0.20) |
| **first_fail** | **`S0_transition_geometry`** |

Interpretation: Phase-1 invent fuel (`next ≈ emb neighbor`) is **absent** on natural text. Codebook/encode can still look healthy.

Full 2-seed head run (S5 WikiText vs S6 det_nn) running overnight → paste means below when done.
