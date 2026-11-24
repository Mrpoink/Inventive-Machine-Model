# Verify Loop 14 — closed-form ICL

Fresh run (`verify_loop14_closedform_icl.py`), 3 seeds, K=32.

## Overall: `CLOSED_FORM_ICL_VERIFIED`

| Check | Result |
|-------|--------|
| Clean / hold / fresh | ~0.87–0.88 |
| Transfer parity | hold ≈ fresh ≈ clean |
| Noise / wrong / shuffle | dead |
| Identity demos ≠ gold map | ~0.21 |
| Constant junk demos | ~0 |
| Beats attention on hold/fresh | ~0.88 vs ~0.21 |
| K helps (8→32 on hold) | 0.47 → 0.89 |

Claim stands under adversarial re-check.
