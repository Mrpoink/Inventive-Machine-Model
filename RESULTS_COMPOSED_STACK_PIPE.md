# Composed stack pipe (IMM-48)

**Overall: `PASS`.** Adversarial verify: **`VERIFIED`**.  
`composed_pass_vs_prior=true`. `composed_pass_vs_best_stack=true`.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits **banned** as open-\(k\).

One stack composed:
1. unlabeled `e2e_middle_Lk`
2. Contractive ES free emit (law-id conditioned; hard rebuild OFF for candidate)
3. block-orth cyclic \(\sigma\)
4. Delta Rule observe-bind

Gated vs IMM-41 prior rails + best-stack anneal wins. No fake beats.

## Scorecard (2-seed mean)

| Meter | Composed pipe | Prior rails | Best-stack | Gate |
|------:|--------------:|------------:|-----------:|:----:|
| unlabeled \(k\) | **0.770** | 0.535 | 0.689 | ✓ ≥0.50 + ≥ anchors−0.02 |
| \(\rho\) (CES) | **0.363** | — | — | ✓ <0.70 |
| free t1 / t4 | **1.000 / 0.788** | hard t4 0.880 | hard t4 0.971 | ✓ ≥0.90 / ≥0.75 |
| cold query-only \(k\) | **0.155** | — | — | ✓ ≤0.35 (~chance) |
| fair compose | **0.995** | — | — | ✓ ≥0.40 |
| block-orth gorilla | **1.000** | freeze 1.0 | prior 1.0 | ✓ ≥0.95 |
| thaw gorilla | **0.000** | — | thaw 0.148 | ✓ ≤0.50 |
| held w/ / w/o bind | **1.000 / 0.000** | 1.0 / 0.0 | 1.0 / 0.0 | ✓ |

Soft snap stays FAIL (t1≈0.70); hard rebuild baseline PASS (t1/t4=1.0). Free emit is **law-conditioned** continuous — not open emit without \(k\).

## Wins vs anchors

`unlabeled_k`, `contractive_es_emit`, `block_orth_gorilla`, `delta_observe_bind`, `fair_compose`, `cold_k_honesty` — all six required for both prior and best-stack.

Informational: free t4 (0.788) sits below best-stack **hard** t4 (0.971). Stack claim is composed softer forms clearing their own gates as one pipe, not a raw addr race against hard rebuild.

## Adversarial VERIFIED

Fresh seed **7**: e2e_k=0.734; ρ=0.371; free_t1/t4=1.0/0.930; hard_t1=1.0; soft_t1=0.727; cold_k=0.23; fair=0.995; gorilla=1.0; thaw=0.0; held 1.0/0.0. `hard_fails=[]`.

## Cross-refs

- Contractive ES emit (IMM-44)
- Delta-rule binding (IMM-46)
- Foundational-form bakeoff (IMM-43) — block-orth + Hebb peer
- Best-stack bakeoff (IMM-41) — prior / composed anchors
- **sequence-delta**: not present in this checkout — cross-ref omitted

## Artifacts

- `public/data/experiment_composed_stack_pipe.json`
- `public/data/verify_composed_stack_pipe.json`
- `python/experiment_composed_stack_pipe.py`
- `python/verify_composed_stack_pipe.py`
- Vendored peers: `experiment_contractive_es_emit.py`, `experiment_delta_rule_binding.py`, `experiment_open_naming_levers.py`
