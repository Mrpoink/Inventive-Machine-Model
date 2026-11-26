# Verify — hostile overall method audit

```bash
export PYTHONPATH=python
python3 python/verify_hostile_overall_method_audit.py
```

Expected: `overall=HOLDS_SCOPED`, `hard_fails=[]`, `soft_general_model_claims=INVALIDATED`.

Depends on prior VERIFIED artifacts:

- `public/data/experiment_shared_rls_delta_layer.json` + `verify_shared_rls_delta_layer.json`
- `public/data/experiment_spectral_stability_ces_optional.json` + `verify_spectral_stability_ces_optional.json`
- `public/data/public_best_method_benchmark_numbers.json` + `verify_public_best_method_benchmark.json`
- `public/data/verify_rails_sticks_audit.json`

Optional live re-runs (this audit host):

```bash
python3 python/verify_shared_rls_delta_layer.py
python3 python/verify_spectral_stability_ces_optional.py
python3 python/verify_public_best_method_benchmark.py
python3 python/verify_rails_sticks_audit.py
```
