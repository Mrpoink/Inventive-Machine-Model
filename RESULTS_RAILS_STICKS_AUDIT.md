# Rails sticks community audit (IMM-38)

**Overall: `VERIFIED`.** Adversarial: **`VERIFIED`.**  
`public_beat_claim=false`. `is_general_model=false`.  
`invalidate_method_wholesale=false`. **`invalidate_general_open_claims=true`.**

Hostile re-verify of drop-rail failures vs rails-on. Store scorecard:
`/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/rails-sticks-audit-verdict.md`

## One-line

Rails are **mixed**: load-bearing for constrained lattice+typed-law spine; sticks/crutches for soft general/open claims. Laundering rails into a general LM **invalidates**. Wholesale “method is fake” **refused**.

## Reproduce

```bash
PYTHONPATH=python python3 python/verify_rails_off_open_tasks.py
PYTHONPATH=python python3 python/verify_crutch_options_campaign.py
PYTHONPATH=python python3 python/verify_rails_sticks_audit.py
```

Artifacts: `public/data/verify_rails_sticks_audit.json` (+ rails-off / crutch JSONs).
