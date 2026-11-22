# Results — idea pipeline (seen vs unseen)

**Config:** vocab=1000, seeds=2, epochs=20, cs=64×8, pca_kmeans  
**Artifact:** `public/data/experiment_idea_pipeline_seen_unseen.json`

## Verdict

**`PIPELINE_ENCODER_WEAK`** (E1≈0.13) — and simultaneously:

| Piece | Wiki | Note |
|-------|------|------|
| Teacher token **seen** | **~0.46** | Decoder *can* do seen given gold idea |
| Teacher token **unseen** | **0.00** | No invent |
| Pipeline token seen | ~0.13 | Next-idea middle weak |
| Next-idea seen / unseen | ~0.20 / ~0.07 | |
| Encoder E1 roundtrip | ~0.13 | Translation gate fail |

`det_nn` teacher seen ~0.71 (pipeline similar) — architecture not broken on geometric world.

## Read

1. **Seen data:** idea-conditioned token decode works at non-trivial level.  
2. **Unseen tokens:** hard fail (0) under holdout-masked train.  
3. **Encoder geometry** (compose↔GloVe roundtrip) is weak — separate from decoder seen success (decoder uses learned idea embeddings, not compose recon).  
4. Geometry issue **not** solved; pipeline does **not** invert (unseen ≫ seen).
