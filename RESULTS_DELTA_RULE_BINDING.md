# Delta-rule binding vs Hebbian invent+bind (IMM-46)

**Overall: `PASS`.** Adversarial verify: **`VERIFIED`**.  
`replaces_additive_hebbian=true`. `public_beat_claim=false`. **`is_general_model=false`**.

Cross-ref: foundational-form bakeoff Arm B Hebbian/softmax-KV (`RESULTS_FOUNDATIONAL_FORM_BAKEOFF.md` / store `docs/foundational-form-bakeoff-verdict.md`).

## Claim

Replace additive Hebbian outer-product invent+bind with **normalized Delta Rule / LMS** (`ΔW = η k̂ ⊗ (t − Wᵀk)`, `k̂ = k/‖k‖²`). Same honesty: observe-bind required; coords-only must not magically succeed. Shared block-orth σ context OK.

## Naming scorecard (2-seed mean)

| Mech | held w/ bind | held w/o bind | coords-only | known | shuffle | Verdict |
|------|-------------:|--------------:|------------:|------:|--------:|:-------:|
| **normalized_delta_rule** | **1.000** | **0.000** | 0.031 | 1.000 | 0.031 | **PASS** |
| hebbian_outer (live) | **1.000** | **0.000** | 0.031 | 1.000 | 0.031 | **PASS** |
| softmax_dynamic_kv (live) | **1.000** | **0.000** | 0.031 | 1.000 | 0.031 | **PASS** |
| prior IMM-43 hebbian | 1.000 | 0.000 | 0.063 | 1.000 | 0.031 | PASS |
| prior IMM-43 softmax KV | 1.000 | 0.000 | 0.063 | 1.000 | 0.031 | PASS |

## Stability under repeated re-binds

| Mech | held @ 8 re-binds | ‖W‖ growth (8× / 1×) | Verdict |
|------|------------------:|---------------------:|:-------:|
| **normalized_delta_rule** | **1.000** | **1.049** | **PASS** |
| hebbian_outer | 1.000 | **8.000** | FAIL (growth) |

Delta converges (extra LMS passes ≈ no-op once error≈0). Additive Hebbian scales ‖W‖ linearly with re-bind count.

## Gorilla context (block-orth σ)

| Mech | gorilla(+1) |
|------|------------:|
| block_orth_cyclic | **1.000** |
| thaw (honesty) | 0.000 |

## Reading

- Delta Rule **peers** Hebbian/softmax-KV on the 1.0/0.0 held naming pattern and honesty traps.
- **Wins on stability**: norm growth ≈1.05 vs Hebbian ×8 under repeated invent-time re-binds.
- Observe-bind remains load-bearing (info-theoretic naming hole unchanged without bind).
- Not a public beat; not a general model.

## Commands

```bash
export PYTHONPATH=python
python3 python/experiment_delta_rule_binding.py
python3 python/verify_delta_rule_binding.py
```

## Artifacts

- `public/data/experiment_delta_rule_binding.json`
- `public/data/verify_delta_rule_binding.json`
- `python/experiment_delta_rule_binding.py`
- `python/verify_delta_rule_binding.py`
- Vendored helper: `python/experiment_open_naming_levers.py` (from IMM-43 bakeoff branch)
