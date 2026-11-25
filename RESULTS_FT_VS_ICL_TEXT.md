# FT vs ICL — text lattice trajectory demos (IMM-29)

**Overall: `PASS`.** Winner: **both_icl_and_ft**.

Mode bits banned at test for open arms. Demos are *text* lattice trajectories `word → word'` under fixed `L_k`, not glossaries.

## Headline

| Arm | Role | k_acc | path_cos | middle_cos | t1 | t4 |
|-----|------|------:|---------:|-----------:|---:|---:|
| **icl_text** | neural ICL text traj | **0.893** | **0.964** | **0.863** | **0.915** | **0.933** |
| **ft_text** | offline FT motion + demo-vote k | **0.992** | **0.997** | **0.866** | **0.996** | **0.996** |
| word_only | glossary text trap | 0.188 | 0.683 | 0.734 | 0.268 | 0.361 |
| query_only | chance | 0.193 | 0.708 | — | 0.257 | 0.374 |
| mode_bits | oracle (not open-k) | 1.000 | 1.000 | — | 1.000 | 1.000 |

Lift ICL−word: Δk=+0.705, Δt1=+0.647.

## Concrete text demo examples

### Example 1 — law `mirror`

Demos:
- `abbest → airstream`
- `administerings → aetiogenic`
- `adrenocorticosteroid → adrenocorticosteroid`
- `absinthol → absconder`
Query: `aclemon → ?`
Gold: `aberrator`

### Example 2 — law `plus1`

Demos:
- `abuleia → abdomina`
- `abandum → abaddon`
- `aborter → aboulic`
- `abbozzo → acier`
Query: `agglutinatively → ?`
Gold: `abend`

### Example 3 — law `plus3`

Demos:
- `aaa → afternoon`
- `adiate → ablactate`
- `abuna → algid`
- `acetoxim → aboudikro`
Query: `abuttal → ?`
Gold: `abderian`

## Reading

Neural ICL text traj demos recover k (~0.89); offline-FT CondMiddle + demo-vote also recovers k (often higher); word-only glossary text fails (~chance). Mode bits banned on open arms. Episode SGD on K=4 demos hurts CondMiddle — not used.

## Artifacts

- `public/data/experiment_ft_vs_icl_text.json`
- `python/experiment_ft_vs_icl_text.py`
- `python/verify_ft_vs_icl_text.py`
