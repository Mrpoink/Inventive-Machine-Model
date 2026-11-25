# Shared RLS-Delta recurrent fast-weight layer (IMM-51)

**Overall: `PASS`.** Adversarial: **`VERIFIED`**.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits **banned**.

Claim: fuse SM-RLS + seq-Delta as **one** shared recurrent fast-weight `(S, P)` vs separate ridge / SM-RLS / Delta.

## Scorecard (2-seed mean)

| Lever | Verdict | Headline |
|-------|:-------:|----------|
| half_icl fused vs ridge/RLS/Delta | **PASS** | fused **0.734** ≈ ridge **0.727** / SM-RLS **0.727**; Delta-LMS 4-pass 0.633 |
| coding/nest vs separate seq-Delta | **PASS** | fused nest **0.961** / state **0.905** (sep 0.968 / 0.922) |
| honesty cold-k | **PASS** | without bind **0.000**; coords **0.031** |

Algebraic fused↔SM-RLS cos ≈ **1.000**. Noise/wrong-walk on fused: **0 / 0**.

## Formula

Adaptive: `S ← S + err (Pk)ᵀ/(1+kᵀPk)`; `P ← P − (Pk)(Pk)ᵀ/(1+kᵀPk)`.  
Explicit β: `S ← S(I−βkkᵀ)+βvkᵀ` (same P). Retrieve `ŷ = S @ q`.

## Reproduce

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
# words_alpha at /tmp/words_alpha.txt
export PYTHONPATH=python
python3 python/experiment_shared_rls_delta_layer.py --n-seeds 2
python3 python/verify_shared_rls_delta_layer.py
```

## Artifacts

- `public/data/experiment_shared_rls_delta_layer.json`
- `public/data/verify_shared_rls_delta_layer.json`
- `python/experiment_shared_rls_delta_layer.py`
- `python/verify_shared_rls_delta_layer.py`
