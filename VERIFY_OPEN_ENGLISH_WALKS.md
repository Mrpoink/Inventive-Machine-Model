# Verify open-English walks

Fresh run (`python/verify_open_english_walks.py`), 3 seeds, epochs=20, K_icl=32.

## Overall: `OPEN_ENGLISH_WALKS_VERIFIED`

| Check | Mean | Pass |
|-------|------|------|
| Assignment RT | 1.0 | yes |
| All held cos | ~0.876 | — |
| Half held cos | ~0.069 | — |
| Half+ICL held cos | ~0.796 | — |
| All ≫ half (Δ) | ~0.807 | yes |
| ICL ≫ half (Δ) | ~0.727 | yes |
| All ≈ ICL on held (Δ) | ~0.080 | yes |
| Expected order all ≥ ICL ≫ half | — | yes |
| ICL noise demos | ~−0.002 | dead |
| ICL wrong-walk demos | ~0.027 | hurts |
| Shuffle y on train | ~0.069 | dead |
| Permute walk maps on train | ~0.123 held | hurts |
| TF half-held emb / tok | ~0.005 / ~0.001 | weak |
| **Register new surface encode RT** | 1.0 | yes |
| **Invent / unused compose RT** | 1.0 | yes |
| **Half alone on new token** | ~0.079 | no help |
| **Register + closed-form ICL** | ~0.802 | helps |

### Inference-time registration — does it help?
- **Alone: no.** New lexicon rows encode on-manifold without μ/σ or EmbMiddle retrain, but half-trained middle stays ~0.08 on those surfaces (same as held).
- **With closed-form ICL demos for that walk: yes.** Cos ~0.80 — same regime as half+ICL on existing held tokens.
- Registration is for “word not on lattice,” not for “walk map never trained.”

Same vocab across arms: one tokenizer / one dataset per seed; arms only filter walk indices.

Artifact: `public/data/verify_open_english_walks.json`
