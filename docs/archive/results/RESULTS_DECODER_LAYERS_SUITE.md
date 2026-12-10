# Decoder layers suite (L1–L5)

Overall: **`COMBO_MATCHES_CONTROLLED_STANDARDS`** → verify **`DECODER_LAYERS_VERIFIED`**

Stepwise checkpoints written under `steps` in the artifact; each layer verified before combine.

## Layer outcomes

| Layer | Winner / reject | Key numbers |
|-------|-----------------|-------------|
| **L1 input** | **single \(x\)** (not seq) | single addr 0.62 ≫ seq 0.16 |
| **L2 emit** | **addr_emit** | addr 0.80; motion→emit yhat 0.13 (weak); constrained word 0; free LM ~0 |
| **L3 B-path** | **known-addr new word** | new word emit 1.0; unused encode OK; emit on unused needs coverage |
| **L4 syntax** | **prefer single \(x\)**; **reject bake into μ** | seq±pos fails for last-addr; don’t put syntax in μ |
| **L5 fork** | **hybrid** | idea-first addr 0.74; ICL 0.62; token-first not idea-preserving |

## Combined stack vs our standards

Survivors: single-\(x\) **AddrEmit** + frozen lattice **B** + **Procrustes ICL** hybrid (no seq decoder, no μ-syntax).

| Metric | Combo | Gate / prior |
|--------|-------|----------------|
| Walk acc@0.8 | **0.85** | ≥0.70 |
| Held ICL acc@0.8 | **0.62** | ≥0.50 |
| Emit addr | **0.84** | ≥0.70 |
| New word known addr | **1.0** | ≥0.80 |
| AG News | **0.47** | ~prior 0.49; ≫ chance 0.25 |
| General LM unlocked | **false** | not claimed |

## Reading
- Your Layer-2 instinct on **addr label** held; motion-then-emit needs a stronger middle before it’s emit-ready.
- **B** works for new surfaces on known addresses without μ/σ retrain.
- **Seq \(x_t\)** did **not** help last-addr emit here (L1/L4); keep sequences for trajectory/motion tasks, not this emit unit test.
- Hybrid matches **controlled** standards; does **not** unlock general English semantics.

Artifacts: `public/data/experiment_decoder_layers_suite.json`, `VERIFY_DECODER_LAYERS_SUITE.md`
