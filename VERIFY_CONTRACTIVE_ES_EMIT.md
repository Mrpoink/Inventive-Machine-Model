# Verify — Contractive ES free emit (IMM-44)

**Verdict: `VERIFIED`.**

```bash
export PYTHONPATH=python
python3 python/experiment_contractive_es_emit.py
python3 python/verify_contractive_es_emit.py
```

Recompute gates + honesty flags + fresh seed 7 traps. `hard_fails=[]`.  
`public_beat_claim=false`.
