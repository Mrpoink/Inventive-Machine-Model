# Loop 11 — Uncertainty / abstain (synthetic harden)

Overall: **`UNCERTAINTY_ABSTAIN_PASS`**

Professor bar: with no gorilla demos, stay uncertain on gorillas — don’t confidently duck-walk them.

| Arm | mode-1 cos | conf duck | conf gorilla | abstain gorilla |
|-----|------------|-----------|--------------|-----------------|
| Duck-only (+ OOD conf labels) | ~0.02 | ~1.0 | ~0.0 | **1.0** |
| Sparse K=32 demos | **~0.92** | ~1.0 | **~1.0** | ~0 |
| Shuffle targets | ~0 | — | — | — |

All gates pass: conf gap, abstain on mode-1, keep mode-0, sparse unlocks walk + confidence, shuffle walk dead.

**Note:** duck-only abstain requires training the conf head with known=0 on gorilla *inputs* (no motion credit). Without that signal, a plain Middle still fills with duck.
