# Scale bake-off: Geom vs matched ComposeTF (dual-GPU)

**Overall: `VERIFIED`.** Adversarial **`VERIFIED`**. `continuity_with_published=true`. **`public_beat_claim=false`**.

## GPU placement

| Tier | What | GPU | `CUDA_VISIBLE_DEVICES` |
|------|------|-----|------------------------|
| light | tiny, fair | RTX 3060 (phys **1**) | `1` |
| heavy | mid, large + general tasks | RTX 5070 (phys **0**) | `0` |

## Capacity ladder (all_sup)

| Point | GPU | d | acc@0.8 g/tf | train s g/tf | GPU MB g/tf | speedup |
|-------|-----|--:|-------------:|-------------:|------------:|--------:|
| tiny | 1·3060 | 32 | 0.897 / 0.653 | 3.16 / 7.29 | 8.8 / 9.6 | 2.31× |
| fair | 1·3060 | 64 | **0.941** / 0.905 | 3.31 / 8.21 | 11.4 / 12.9 | 2.48× |
| mid | 0·5070 | 128 | 0.960 / **1.000** | 3.67 / 7.26 | 39.1 / 42.6 | 1.98× |
| large | 0·5070 | 256 | **1.000** / 0.999 | 5.04 / 14.16 | 57.7 / 69.2 | 2.81× |

## Adversarial

Walks fair all_held **SIMILAR**; leak 12k/25ep **IMPROVED_LEAK** (+0.017) refused as beat. Shuffle/zero/wrong-map pass.

## General Transformer-shaped probes (proxies)

Honest scope: lattice/compose shapes — **not** HumanEval / GSM8K / long-doc QA.

| Task | Geom | TF | Note |
|------|-----:|---:|------|
| Long-context T=128 next-compose | 1.00 | 1.00 | geom leaner mem (227 vs 627 MB) |
| Coding bracket valid | 1.00 | 1.00 | chance 0.50 |
| Coding nest depth | 0.983 | **0.995** | chance 0.50 |
| CoT 2-hop shared recipe (direct/chain) | 1.00 / 1.00 | 1.00 / 1.00 | multi-recipe hard for both |
| SST-2 / AG News | 0.525 / 0.474 | **0.555** / 0.477 | compose→clf bridge |

## Run

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
CUDA_VISIBLE_DEVICES=1 .venv/bin/python python/experiment_scale_bakeoff.py --tier light
CUDA_VISIBLE_DEVICES=0 .venv/bin/python python/experiment_scale_bakeoff.py --tier heavy
CUDA_VISIBLE_DEVICES=0 .venv/bin/python python/experiment_scale_general_tasks.py
.venv/bin/python python/verify_scale_bakeoff.py
```

Artifacts: `public/data/scale_bakeoff_numbers.json`, `experiment_scale_general_tasks.json`, `verify_scale_bakeoff.json`.
