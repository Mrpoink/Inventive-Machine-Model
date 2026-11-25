# Verify — Delta-rule binding (IMM-46)

**Verdict: `VERIFIED`.** `hard_fails=[]`. `soft_fails=[]`.

Fresh seed **7**: delta with/without=1.0/0.0; coords=0.0; known=1.0; shuffle=0.0; block_orth gorilla=1.0; thaw=0.0; delta ‖W‖ growth≈1.05; Hebb growth=8.0.

```bash
export PYTHONPATH=python
python3 python/verify_delta_rule_binding.py
```

Artifact: `public/data/verify_delta_rule_binding.json`
