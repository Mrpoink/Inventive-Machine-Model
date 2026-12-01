# Compositional sub-cabinets versus a basin-widened encoder

Overall **PARTIAL**. Arm A **FAIL**. Arm B **PASS**. Arm C was not run.

`public_beat_claim=false`. `is_general_model=false`. `hard_fails=[]`.

Budget: C=256, S=16, d=64. Noise length τ = 0.25 d_min on the query frame. Rail-free arms do not rebuild between steps. k̂ is a causal two-step factorized history. The single-frame law stays near 0.20.

| Arm | Gorilla t1 | Gorilla t4 | Gap vs raw net | Verdict |
|---|---:|---:|---|---|
| A product factors | 0.067 | 0.071 | −0.559 / −0.353 | FAIL |
| B basin training | 0.387 | 0.987 | +0.066 / +0.215 | PASS |
| Hard rebuild | 1.000 | 1.000 | upper bound | not eligible |

Arm A still has sibling hit 0.986 (bar 0.20), clean gorilla plus1 1.0, and birth false-lock 0. The free path on gorilla rows is worse than a raw residual skip on the same lattice.

Arm B's four-step margin is the pass. The one-step margin is 0.066 pooled, and seed 45 alone is 0.015. ρ, one-step error over the noise length, is 5.91. The local gain is 1.27. The hard rebuild remains exact.

Blind seed 7 repeats A's miss and B's margins. No hidden snap, no future peek, no single-frame leak.

Numbers: `public/data/experiment_subcabinet_vs_basin.json`. Blind: `public/data/verify_subcabinet_vs_basin.json`.
