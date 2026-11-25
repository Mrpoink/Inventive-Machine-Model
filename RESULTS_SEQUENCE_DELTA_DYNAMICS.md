# Sequence Delta dynamics — three upgrades (IMM-47)

**Overall: `PASS`.** Adversarial verify: **`VERIFIED`**.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits **banned** as open-\(k\).

Cross-ref: [`RESULTS_DELTA_RULE_BINDING.md`](RESULTS_DELTA_RULE_BINDING.md) / store `docs/delta-rule-binding-verdict.md`.

## Claim

Upgrade static Hebbian / 16-pass Delta invent+bind with three sequence levers:

1. **Per-token sequence dynamics** — one LMS/Delta update per token:
   \(S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top\) (no 16-pass invent loop).
2. **Unlock \(\beta_t \in [0,2]\)** — Householder / sign-flip regime \(\beta>1\) vs clipped \((0,1]\).
3. **Dynamic keys from motion state** (stack-depth pointer) vs static char-keys.

Honesty unchanged: cold-\(k\) / coords-only naming traps stay weak.

## Lever scorecard (2-seed mean)

| Lever | Verdict | Headline numbers |
|-------|:-------:|------------------|
| **1 per-token seq dynamics** | **PASS** | dyn β≤1 state **0.919** / nest **0.970** / bracket **0.944**; beats Hebbian online state 0.645 by **+0.274**; no 16-pass |
| **2 β unlock [0,2]** | **PASS** | static polarity β≤1 **0.167** → β∈[0,2] **0.927** (Δ**+0.760**); max β=2 used |
| **3 dynamic motion keys** | **PASS** | dyn vs static (β≤1): state **0.919** vs **0.396** (Δ**+0.523**); nest **0.970** vs **0.667** |

## Mechanism table

| Mech | state (parent) | nest | bracket | polarity (flips) | max β |
|------|---------------:|-----:|--------:|-----------------:|------:|
| hebbian_online_static | 0.331 | 0.399 | 0.527 | 0.167 | 0 |
| hebbian_online_dynamic | 0.645 | 0.907 | 0.756 | 0.281 | 0 |
| seq_delta_static_β01 | 0.396 | 0.667 | 1.000 | 0.167 | 1 |
| seq_delta_static_β02 | 0.409 | 0.666 | 1.000 | **0.927** | **2** |
| **seq_delta_dyn_β01** | **0.919** | **0.970** | **0.944** | 0.083 | 1 |
| seq_delta_dyn_β02 | 0.907 | 0.961 | 0.949 | **1.000** | **2** |

## Honesty (IMM-46 peer)

| Meter | Value |
|-------|------:|
| held w/ observe-bind | 1.000 |
| held w/o bind (cold k) | **0.000** |
| coords-only | **0.031** |

## Whitening note (naming, optional)

Orthogonal/whitened keys → LMS invent+bind converges in **1–2 passes**; overlapping char-keys needed ~16 in IMM-46. Sequence claim uses per-token online updates, not multi-pass invent.

## Prior coding-bracket proxies (anchors)

rails_off bracket 0.812 / TF 1.000 / structure nest 0.873 / best-stack bracket ≈0.56.  
This suite’s dyn Δ nest≈0.97 / bracket≈0.94 on the synthetic opcode proxy — **not** a public beat.

## Commands

```bash
export PYTHONPATH=python
python3 python/experiment_sequence_delta_dynamics.py
python3 python/verify_sequence_delta_dynamics.py
```

## Artifacts

- `public/data/experiment_sequence_delta_dynamics.json`
- `public/data/verify_sequence_delta_dynamics.json`
- `python/experiment_sequence_delta_dynamics.py`
- `python/verify_sequence_delta_dynamics.py`
