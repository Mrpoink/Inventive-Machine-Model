# Structure-as-idea-motion in general training (IMM-30)

**Overall: `VERIFIED`.** Gauge honesty verify: **`VERIFIED`**.  
`public_beat_claim=false`. **Separate from FT-vs-ICL text bake-off.**

## Did prior benches already do this?

**No.** Scale bake-off / arm-budget general probes trained `EmbMiddle` on flat ortho walks (walk quality) and coding `GeomPoolClf` from scratch. They did **not** mix nested slot/cabinet walks (structure-as-idea-motion) into general training before measuring final trajectories + coding proxy.

## Protocol

| Arm | General train | Eval |
|-----|---------------|------|
| **baseline** | flat ortho walks only | final T-step traj + coding warm-start |
| **structure** | 50/50 mix nested slot/cabinet walks + flat ortho | same |

Nested walks: cabinet push/pop stack with inner slot laws (`+1`, `+3`, `mirror`), rebuild on lattice. Coding proxy = synthetic opcode+bracket programs (not HumanEval).

Budget (honest, not fair-20k continuity): 4k vocab / 64×16 / d=64 / 4k train / 12+8 ep / 2 seeds (+ fresh 7).

## Before / after (2-seed mean)

| Meter | Baseline | Structure | Δ |
|-------|---------:|----------:|--:|
| nested middle cos | 0.235 | **0.796** | **+0.561** |
| flat traj t1 cos | 0.193 | 0.213 | +0.020 |
| flat traj t4 cos | −0.004 | −0.004 | ~0 |
| flat traj t1 addr | 0.055 | 0.080 | +0.025 |
| coding bracket_valid | 0.590 | 0.590 | 0.000 |
| coding nest_depth | 0.810 | **0.873** | **+0.063** |
| nested final cos | 0.021 | 0.030 | +0.009 |
| zero / shuffle (structure) | — | 0.008 / 0.073 | die |

## Reading

- Structure mix **learns** nested slot/cabinet motion (0.80 cos; baseline ~0.23 on the same probe).
- **nest_depth** coding proxy lifts (~+6 pts); **bracket_valid** unchanged at this budget.
- Flat final trajectories: small t1 lift; t4 still dead (horizon hole unchanged).
- Not a public beat; not FT-vs-ICL.

## Artifacts

- `public/data/experiment_structure_general_train.json`
- `public/data/verify_structure_general_train.json`
- `python/experiment_structure_general_train.py`
- `python/verify_structure_general_train.py`
