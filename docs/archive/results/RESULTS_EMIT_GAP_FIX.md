# Emit gap: more train vs noise vs train-on-ŷ

| Arm | gold \(y\) | \(\hat y\) | gap |
|-----|------------|------------|-----|
| A0 gold 20ep | 0.661 | 0.409 | 0.252 |
| A more gold 60ep | 0.668 | 0.382 | 0.286 |
| B noise σ≈0.058 | 0.658 | 0.377 | 0.281 |
| B2 noise 2σ | 0.547 | 0.326 | 0.220 |
| C train on ŷ | 0.508 | **0.656** | −0.15 |
| **D mix gold+ŷ** | **0.659** | **0.653** | **0.006** |

**Recommendation:** mix (or train on ŷ). More epochs and isotropic noise do not close the gap.
