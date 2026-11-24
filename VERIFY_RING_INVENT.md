# Ring invent 0.90 — **INFLATED**

Overall: **`LOOP3_INVENT_INFLATED`**

| Check | Result |
|-------|--------|
| Standard holdout on-ring fraction | **97.5%** (confound) |
| Learned `ring_only` held acc | 0.904 |
| **Hardcoded** ring oracle (no learning) | **0.904** (gap **0**) |
| **Always predict self (a→a)** | **0.904** |
| Off-ring-only holdout | **0.0** |
| On-ring-only holdout | 0.94 |

The 0.90 was not “inventing transitions.” It was: (1) holdout edges almost all obey the ring we baked into \(P\), and (2) the dominant move is **self-loop**, which a fixed rule hits without learning anything about held edges.

Real invent stress (off-pattern withheld edges): **fails completely.**
