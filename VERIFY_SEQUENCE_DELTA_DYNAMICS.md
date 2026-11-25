# Verify — Sequence Delta dynamics (IMM-47)

**Verdict: `VERIFIED`.** `hard_fails=[]`.

Fresh seed **7**: dyn β01 state/nest hold; dynamic keys beat static on parent-state; β unlock lifts polarity (static β02 ≫ β01); honesty cold-k / coords-only unchanged.

```bash
export PYTHONPATH=python
python3 python/verify_sequence_delta_dynamics.py
```
