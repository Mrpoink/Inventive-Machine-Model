# Anneal scaffold campaign (IMM-40)

**Verify: `VERIFIED`.** `public_beat_claim=false`. `is_general_model=false`. Mode bits **not** open-k.

Stabilize each scaffold, then anneal toward a softer open form. Winner = anneal PASS; else **NONE**.

| Arm | Stabilize | Anneal | Winner |
|-----|:---------:|:------:|--------|
| e2e middle→Lk (raw context) | mode k=1.0 | k≈0.71 t1/t4≈0.84/0.85 | **`e2e_middle_Lk`** |
| aux invent loss (held births) | invent+bind held=1.0 | held=0.0 (probe-only) | **NONE** |
| law+rebuild → soft snap | t1/t4≈1.0 | soft t1≈0.01 | **NONE** |
| shared cabinet prior | gorilla=1.0 | prior gorilla=1.0 σcos=1.0 | **`shared_cab_prior`** |
| structure → open emit | nested cos≈0.86; law t1=1.0 | open t1≈0.06 | **NONE** |

## Reading

- **Clears:** unlabeled raw-context e2e middle→Lk anneals away mode-bit oracle (still not pure query-only; windows are unlabeled traj). Shared σ prior replaces hard-freeze *codepath* while keeping ring geometry; naked thaw dies (gorilla≈0.15).
- **Does not clear:** invent+bind (aux invent on birth-train split does not transfer to true held without bind); soft snap emit; open free emit after structure curriculum.
- **Not a general model. No public beat.**

## Reproduce

```bash
export PYTHONPATH=python
python3 python/experiment_anneal_scaffold_campaign.py
python3 python/verify_anneal_scaffold_campaign.py
```

## Artifacts

- `public/data/experiment_anneal_scaffold_campaign.json`
- `public/data/verify_anneal_scaffold_campaign.json`
- `python/experiment_anneal_scaffold_campaign.py`
- `python/verify_anneal_scaffold_campaign.py`
