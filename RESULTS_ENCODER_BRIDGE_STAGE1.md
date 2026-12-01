# Stage-1 orthogonal subspace encoder bridge

**FAIL.** Gates A, B, and C miss. The scramble, the step-0 law, and the i.i.d. law pass. `hard_fails` is empty.

Held nouns 24–31, held phrasing templates, seeds 51–55. 15360 soft masses on steps 1–3. Blind seed 8 is outside the pool. `public_beat_claim=false`. `is_general_model=false`.

| Arm | Steps 1–3 | Step 2 | Role read |
|---|---:|---:|---:|
| Orthogonal + (h, S) + slot delta | 0.182 | 0.191 | 0.315 |
| Unfactored | 0.0625 | 0.0625 | 0.063 |
| Static average | 0.0625 | 0.062 | 0.061 |
| Empty thought | 0.122 | 0.122 | 0.130 |
| Causal transformer | 0.0625 | 0.0625 | — |
| Hard rail (not eligible) | 0.316 | — | — |

Role accuracy clears 0.80 on one seed (52) and stays near the floor on three. The thought gap on that seed is 0.174, under the 0.25 bar, and step 2 is 0.360, under 0.60. Scramble returns the role read to 0.064. Step-0 law is 0.204. The i.i.d. primary is 0.129. The adjective spike births at 0.367.

Gate hash `58ad81c0220323afd42cddfc946a99b5279618c93e812916d0fc819fbde6b2b3`. Scorecard: `public/data/experiment_encoder_bridge_stage1.json`. Blind audit: `public/data/verify_encoder_bridge_stage1.json`.

This is a generated 32-noun world. It is not a public beat and not a general model.
