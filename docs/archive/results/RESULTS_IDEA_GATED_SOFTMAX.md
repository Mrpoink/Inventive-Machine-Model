# Idea-gated token softmax

Local rerun. Overall: **`IDEA_GATED_PASS`**

Pipeline: attend Idea sequence → propose next `ê` / `(c,p)` → score **existing** tok rows → softmax → spelling. Holdout never CE-targeted.

| Method | Verdict | Role |
|--------|---------|------|
| **idea_soft** | **PASS** | Predict `ê`; softmax(−‖ê−tok‖/T) over full tok table |
| flat_ce | FAIL_INVENT | Standard CE over token ids — holdout **0.000** |
| cabinet_soft | FAIL_INVENT | Soft α⊗β over lattice ids — no invent |
| idea_attend_soft | FAIL_INVENT | Attend μ/σ banks → `ê` — did not clear bars |

## Means (hold / seen / h/s / Δrot)

| Cell | idea_soft | flat_ce |
|------|-----------|---------|
| M/slot_dominates | **0.865 / 0.861 / 1.00 / 0.000** | 0.000 / 0.849 |
| S/slot_dominates | **0.844 / 0.872 / 0.97 / −0.03** | 0.000 / 0.862 |
| M/additive | 0.789 / 0.862 / 0.92 / −0.08 | 0.000 / 0.842 |
| M/additive_hi_sep | 0.423 / 0.858 / 0.49 / −0.44 | 0.000 / 0.836 |
| S/additive | 0.504 / 0.871 / 0.58 / −0.37 | 0.000 / 0.859 |
| S/additive_hi_sep | 0.163 / 0.865 / 0.19 / −0.71 | 0.000 / 0.857 |

## Reading
1. Your picture works in the **idea_soft** form: think in Idea-space, then softmax over **existing** tokens licensed by distance to `ê`.
2. Flat CE never invents (holdout literally 0) — closed-id training plague.
3. Factor softmax (`cabinet_soft`) and bank-attention (`idea_attend_soft`) are not enough alone under this protocol.
4. Strongest where drawers dominate geometry; weaker on hi-sep / some additive cells — same regime notes as lattice remedies.
