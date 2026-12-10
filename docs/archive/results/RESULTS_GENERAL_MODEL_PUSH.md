# General-model push (4 gaps) — verified

**`GENERAL_PUSH_VERIFIED`** — claims checked; labels consistent with gates.

| Gap | Result | Headline |
|-----|--------|----------|
| 1 Scale labeling | **PASS** | Held-out pair gap 0.27 vs structured 0.04 (12k vocab, WN+PMI2) |
| 2 Fluent emit | **PASS** | emit@ŷ 0.71; T=3 rollout 0.30; ablations ~0 |
| 3 Multi-step knowledge | **PARTIAL** | cos@t1 0.91 → cos@t4 ~0 (horizon collapse) |
| 4 Transfer | **PARTIAL** | Fair held-walk: ICL 0.51 ≫ middle 0.10 ≫ noise ~0; ICL not yet “strong” (≥0.55) |

## Holes left
1. Labeling still **WordNet-assisted** — not pure unsupervised semantics.
2. Emit is **constrained surface retrieval**, not open English LM fluency.
3. Idea dynamics **die by step 4** — no long-horizon / world knowledge.
4. Freeze+register+ICL works as a **toy transfer** (beats noise & frozen middle) but not production-domain proven / not strongly fluent.

Spine still holds: compose → motion → mix emit, with semantic clothing.
