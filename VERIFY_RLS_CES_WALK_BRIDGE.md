# Verify — RLS / CES walk-bridge (IMM-50)

**`VERIFIED`**. `hard_fails=[]`.

Fresh seed **7** recomputes both levers under fair budget.

| Check | Result |
|-------|--------|
| Lever1 verdict stable | PASS (RLS=ridge) |
| Lever2 verdict stable | FAIL (half_icl CES=0) |
| Algebraic RLS↔ridge cos | ≈1.0 |
| Noise / wrong-walk traps | dead |
| Cold zero-ctx honesty | holds |
| `public_beat_claim` | false |
| `is_general_model` | false |

Artifacts: `public/data/verify_rls_ces_walk_bridge.json`.
