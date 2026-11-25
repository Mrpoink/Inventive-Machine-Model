# Arm time/space + train-budget tie (IMM-28)

Geom (EmbMiddle / Procrustes) vs matched ComposeTF. **`VERIFIED`**. **`public_beat_claim=false`**.

## GPU placement

| Tier | What | GPU | `CUDA_VISIBLE_DEVICES` |
|------|------|-----|------------------------|
| light | walk arms | RTX 3060 (phys **1**) | `1` |
| heavy | budget sweep + proxies | RTX 5070 (phys **0**) | `0` |

## Walk arms (2-seed, GPU1)

| Arm | Geom @0.8 | TF @0.8 | train s g/tf | GPU MB g/tf |
|-----|----------:|--------:|-------------:|------------:|
| all_sup | **0.941** | 0.905 | 2.89 / 6.04 | 10 / 12 |
| half_sup | 0 | 0 | 1.24 / 2.95 | 12 / 13 |
| half_icl | **0.561** | 0 | 12.2 / 1.68† | 3 / 69 |
| icl_only | **0.561** | 0 | 10.5 / 0.34† | 4 / 70 |

† Geom ICL wall = Procrustes episode solve (not SGD).

## Budget (GPU0) — fair all_sup grid

| Criterion | n×ep | geom / tf | train s | GPU MB |
|-----------|------|-----------|---------|--------|
| Min meaningful tie (max≥0.10) | **2500×20** | 0.192 / 0.180 | 0.58 / 1.54 | 34 / 36 |
| Geom ≥ fair TF baseline 0.918 | **10000×20** | 0.941 / 0.905 | 1.79 / 4.68 | 34 / 36 |

## Proxies (four arms; GPU0)

- LC T=32: all_sup both 1.0; half_sup 0.19/0; ICL Procrustes 1.0 vs TF meta 0
- Coding bracket: **TF 1.0** beats geom under all arms
- CoT supervised: both 1.0; ICL ~0.09

## Reproduce

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=python .venv/bin/python python/experiment_arm_budget_tie.py --tier light
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/experiment_arm_budget_tie.py --tier heavy
PYTHONPATH=python .venv/bin/python python/verify_arm_budget_tie.py
```

Artifacts: `public/data/experiment_arm_budget_tie_{light,heavy}.json`, `verify_arm_budget_tie.json`.
