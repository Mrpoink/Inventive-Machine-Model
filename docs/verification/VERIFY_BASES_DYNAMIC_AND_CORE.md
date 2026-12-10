# Bases covered (extra verifies)

`verify_bases_dynamic_token_and_core.py` → **`BASES_COVERED`**

## V1 — Mid-session new tokens (no weight retrain)
| Check | Pass |
|-------|------|
| New surface on existing drawer | yes |
| Unused \((c,s)\) invent on-manifold | yes |
| Register token mid-session + encode | yes |
| Off-manifold random ≠ lattice | yes |
| Closed-form ICL still works on pool | ~0.89 |

## V2 — Core bundle re-check
Sparse unlock + uses-\(z\); abstain gap; closed-form hold-map ICL + noise dead — all **PASS**.
