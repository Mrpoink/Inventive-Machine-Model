# Stage-1d orthogonal subspace encoder bridge

**FAIL.** Winner arm is 1d-PosFree. Gate 0 survives on both eligible arms, 10 of 10. Gates A, B, and C miss. SplitTrunk's scramble trap passes; PosFree's is PARTIAL. Step-0 and i.i.d. pass. `hard_fails` is empty.

Held nouns 24–31, held phrasing templates, seeds 51–60. 30720 calibrated masses on steps 1–3. Blind seed 8 is outside the pool. `public_beat_claim=false`. `is_general_model=false`. The text world is the stage-1 world. Branched from PR #70, not PR #72. Stage 1b bars were not lowered.

| Arm | Steps 1–3 | Step 2 | Role read |
|---|---:|---:|---:|
| 1d-SplitTrunk | 0.709 | 0.816 | 0.928 |
| 1d-PosFree | 0.722 | 0.833 | 0.964 |
| Unfactored, 48-ep + σ-ring | 0.575 | 0.654 | 0.781 |
| Empty thought | 0.220 | 0.220 | 0.763 |
| Hard rail (not eligible) | 0.964 | — | — |
| Joint Orthogonal (PR #70 ref) | 0.480 | 0.542 | 0.636 |

Role-from-μ falls to chance on both eligible arms (0.058 and 0.0625). SplitTrunk keeps inter-noun cosine at 0.033; PosFree leaves it at 0.711. The thought gaps clear 0.25. The unfactored soft gaps sit at 0.134 and 0.147, under 0.15, because the same-budget Unfactored arm also escapes. Far birth under the clipped tau_dist is 0.856 to 0.875. The energy spike is 0.121 to 0.171. Subjectless train negatives birth at 0.20 to 1.0. Seed 51 repeated with gap 0.

Gate hash `aeb28f8aa4c13b7e836af9527dc9016582208d2303749a6ff3f3435b74e59060`. Scorecard: `public/data/experiment_encoder_bridge_stage1d.json`. In-package audit: `public/data/verify_encoder_bridge_stage1d.json`.

This is a generated 32-noun world. It is not a public beat and not a general model.
