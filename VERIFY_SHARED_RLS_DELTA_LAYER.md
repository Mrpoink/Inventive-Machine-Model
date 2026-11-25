# Verify — shared RLS-Delta fused layer (IMM-51)

**`VERIFIED`**. Fresh seed **7**. `hard_fails=[]`.

Checks: fused≈ridge/SM-RLS; coding peer seq-Delta; cold-k honesty; algebraic cos≈1; noise/wrong-walk dead; no public-beat / general-model laundering.

```bash
export PYTHONPATH=python
python3 python/verify_shared_rls_delta_layer.py
```
