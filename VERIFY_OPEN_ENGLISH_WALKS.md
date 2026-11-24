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

Claim from `RESULTS_OPEN_ENGLISH_WALKS.md` stands under adversarial re-check: **all ≥ half+ICL ≫ half** on held walks; closed-form ICL needs correct walk demos; pairing and walk identity matter; tiny Transformer does not recover held-walk geometry.

Artifact: `public/data/verify_open_english_walks.json`
