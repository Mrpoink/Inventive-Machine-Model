# Geometric motion → emit training

Overall: **`MOTION_EMIT_PASS`** → **`MOTION_EMIT_VERIFIED`**

Trained EmbMiddle on \(x\mapsto y=Wx\), then AddrEmit on gold \(y\mapsto\) address; inference feeds \(\hat y\).

| Metric | Value |
|--------|-------|
| middle cos | 0.875 |
| emit @ gold \(y\) | 0.662 |
| emit @ \(\hat y\) | 0.383 |
| emit @ raw \(x\) (wrong) | 0.035 |
| emit @ zero / shuffle | ~0 |

Hard example for hand math: **`MOTION_EMIT_HARD_EXAMPLE.md`**
