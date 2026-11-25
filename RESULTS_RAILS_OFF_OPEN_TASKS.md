# Rails-off IMM vs matched ComposeTF (IMM-36)

**Overall: `VERIFIED`.** Adversarial: **`VERIFIED`**.  
`continuity_with_published≈true` (rails_off fair compose ≈ published geom). **`public_beat_claim=false`**.

Question: do law+rebuild / ICL / mode act as crutches a standard TF does not get — and without them, can free EmbMiddle compete on open tasks?

## Arms

| Arm | Definition |
|-----|------------|
| **rails_off** | free EmbMiddle only (no law rebuild, no ICL, no mode bits) |
| **rails_on** | + lattice rebuild snap; + Procrustes ICL; + mode-bit oracle (`is_open_k=false`) |
| **tf** | param-matched ComposeTF (no vocab embed) |

Fair world: 20k / 256×16 / d=64 / 10k·20ep / `words_20k`. Proxies: 12 epochs. 2 seeds. Host: CPU (`cursor` cloud).

## Fair compose (acc@0.8, held)

| Meter | rails_off | rails_on | TF |
|-------|----------:|---------:|---:|
| all_sup | **0.941** | free 0.944 / **rebuild snap 0.000** | 0.895 |
| half_icl | — | Procrustes **0.648** | meta **0.000** |
| mode oracle / noise | — | **1.000** / 0.112 | — |

Params TF/geom ≈ 0.990. Rebuild snap of continuous \(Wx\) onto lattice **kills** accuracy — gold next-compose is not a lattice address. Mode oracle is a side-channel crutch (`is_open_k=false`).

## Long-context T=32

| rails_off | rails_on rebuild | rails_on ICL | TF |
|----------:|-----------------:|-------------:|---:|
| **1.000** | 0.000 | **1.000** | **1.000** |

## Coding proxy (rails **not** applicable)

Law+rebuild/ICL/mode do not define bracket validity. rails_on = rails_off = free GeomPoolClf.

| Subtask | rails_off | TF | Chance-ish |
|---------|----------:|---:|-----------:|
| bracket_valid | 0.812 | **1.000** | ~0.50 |
| nest_depth | 0.982 | **0.999** | ~0.50 |

**TF wins bracket** — recorded, not a geom beat.

## CoT 2-hop (shared recipe)

| rails_off direct | chain+rebuild | oracle map | wrong law +1×2 | TF |
|-----------------:|--------------:|-----------:|---------------:|---:|
| **1.000** | 0.000 | **1.000** | **0.000** | **1.000** |

## Rails-off vs TF (no crutches)

| Task | Competes? |
|------|:---------:|
| fair compose | yes (0.941 ≥ 0.895) |
| long-context | yes (tie 1.0) |
| coding bracket | **no** (TF 1.0) |
| coding nest | yes (~tie) |
| cot | yes (tie 1.0) |

**4/5** meters. Crutches that TF does not get: **Procrustes ICL** (0.65 vs TF meta 0) and **mode-oracle** (1.0; not open-k). Lattice rebuild snap on continuous open tasks is a **harmful** rail here, not a free win.

## Adversarial VERIFIED

Params matched; `public_beat_claim=false`; mode `is_open_k=false` + noise hurts; coding rails_on≡off; wrong-law dies; ICL ≫ TF ICL; continuity soft OK.

## Reproduce

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
PYTHONPATH=python python python/experiment_rails_off_open_tasks.py --device auto
PYTHONPATH=python python python/verify_rails_off_open_tasks.py
```

Artifacts: `public/data/experiment_rails_off_open_tasks.json`, `public/data/verify_rails_off_open_tasks.json`.
