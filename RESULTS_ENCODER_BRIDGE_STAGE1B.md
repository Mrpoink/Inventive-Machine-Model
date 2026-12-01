# Stage-1b orthogonal subspace encoder bridge

**FAIL.** Gate 0 survives, 9 of 10 tickets escape. Gates A, B, and C miss. The scramble, the step-0 law, and the i.i.d. law pass. `hard_fails` is empty.

Held nouns 24–31, held phrasing templates, seeds 51–60. 30720 calibrated masses on steps 1–3. Blind seed 8 is outside the pool. `public_beat_claim=false`. `is_general_model=false`. The text world is the stage-1 world.

| Arm | Steps 1–3 | Step 2 | Role read |
|---|---:|---:|---:|
| Orthogonal + (h, S) + slot delta | 0.480 | 0.542 | 0.636 |
| Unfactored | 0.125 | 0.129 | 0.128 |
| Static average | 0.063 | 0.065 | 0.062 |
| Empty thought | 0.206 | 0.206 | 0.588 |
| Causal transformer, matched init | 0.446 | 0.417 | — |
| Hard rail (not eligible) | 0.636 | — | — |

The transformer's mass is its own softmax. The bridge's mass is the law softmax at coefficient 5.3, whose perfect score is at least 0.990. Role accuracy clears 0.80 on three seeds and stays at 0.152 on seed 58. No seed reaches 0.85. The pooled thought gap is 0.274, over the 0.25 bar, and the 0.25 margin holds on 7 of 10 seeds. The bar was 8. Step 2 is 0.542, under 0.60. Scramble returns the role read to 0.063. Step-0 law is 0.179. The i.i.d. primary is 0.222. Inter-noun cosine is 0.076. Role-from-μ is 0.431. The different-adjective spike agrees at 0.875, and the honest far-birth rate is 0.013.

Gate hash `7f0c8fc6228a45a08ccabbffcd12b57c1898e8507caa678bd91c83fd3935787a`. Scorecard: `public/data/experiment_encoder_bridge_stage1b.json`. In-package audit: `public/data/verify_encoder_bridge_stage1b.json`.

This is a generated 32-noun world. It is not a public beat and not a general model.
