# Scale bake-off: Geom vs matched ComposeTF (dual-GPU)

**Overall: `CLEAN_CONTINUITY`.** `continuity_with_published=true`. **`public_beat_claim=false`**.

Fixed fair-budget world; capacity ladder only. Host: BigDaddysUbuntuMachine.

## GPU placement

| Tier | Points | GPU | `CUDA_VISIBLE_DEVICES` |
|------|--------|-----|------------------------|
| light | tiny, fair | RTX 3060 (physical **1**) | `1` |
| heavy | mid, large | RTX 5070 (physical **0**) | `0` |

## Scaling table (all_sup, 2-seed mean)

| Point | GPU | d | params g / tf | acc@0.8 g / tf | train s g / tf | peak GPU MB g / tf | speedup |
|-------|-----|--:|--------------:|---------------:|---------------:|-------------------:|--------:|
| tiny | 1·3060 | 32 | 24864 / 24352 | 0.8969 / 0.6534 | 3.16 / 7.29 | 8.8 / 9.6 | 2.31× |
| fair | 1·3060 | 64 | 98880 / 97920 | **0.9412** / 0.9054 | 3.31 / 8.21 | 11.4 / 12.9 | 2.48× |
| mid | 0·5070 | 128 | 394368 / 392512 | 0.9602 / **1.0000** | 3.67 / 7.26 | 39.1 / 42.6 | 1.98× |
| large | 0·5070 | 256 | 1575168 / 1571520 | **1.0000** / 0.9988 | 5.04 / 14.16 | 57.7 / 69.2 | 2.81× |

## Continuity + leak

CPU fair spine recovers published all_sup geom/TF exactly; half=0/0; ICL SIMILAR.  
Walks 12k/25ep +0.0172 = **IMPROVED_LEAK** — not a beat.

## Run

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
CUDA_VISIBLE_DEVICES=1 .venv/bin/python python/experiment_scale_bakeoff.py --tier light
CUDA_VISIBLE_DEVICES=0 .venv/bin/python python/experiment_scale_bakeoff.py --tier heavy
```

Artifacts: `public/data/scale_bakeoff_numbers.json`, `experiment_scale_bakeoff_{light,heavy}.json`.
