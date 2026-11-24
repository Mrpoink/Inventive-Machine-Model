# Loop 5 / 5b — Two-mode (“duck vs gorilla”) + idea-noise

Adversarial policy enforced (shuffle / single-mode oracles / feature vs context noise / large n).

## Loop 5a — Ambiguous-band holdout → `TWOMODE_NOISE_FAIL`
Hold out \(|\bar z|\) small (\(n=4200\)).
| | ambig cos | mode match |
|--|-----------|------------|
| Plain | 0.870 | 0.950 |
| z-noise + recompute | 0.879 | 0.957 |
| c-noise only | 0.871 | 0.948 |
| Shuffle | ~0 | — |
| Ceiling | 0.969 | — |

Plain **already** reads the mode. Noise lift &lt; 0.03 → no PASS. Shuffle dead (OK).

## Loop 5b — Hard mode-1 holdout → `MODE_HOLDOUT_NOISE_FAIL` (setup valid)
Train **only** clear mode-0; eval clear mode-1 (\(n\approx 5700\)).

| | mode-1 cos | mode match |
|--|------------|------------|
| Plain | **0.05** ≈ always-\(f_0\) | **0.0** |
| z-noise flip + recompute | **0.05** | **0.0** |
| c-noise only | 0.05 | 0.0 |
| always \(f_1\) oracle | **1.0** | — |
| Ceiling (both modes) | **0.996** | 1.0 |
| Shuffle | ~0 | — |

**Adversarial OK:** plain stuck on wrong mode; ceiling proves learnable; shuffle dead; \(n\) large.  
**Claim fail:** z-noise never unlocked \(f_1\) — model keeps applying duck-walk to gorillas.

## Reading
Your idea needs the train set to **actually experience** enough recomputed cross-mode examples. Clamped Gaussian z-noise on mode-0 mass didn’t produce a usable flip signal for the MLP. Next lever (if continued): **forced mode-flip augmentation** (explicitly negate z / set mode bit on a fraction of batch) + recompute — still adversarial-gated.
