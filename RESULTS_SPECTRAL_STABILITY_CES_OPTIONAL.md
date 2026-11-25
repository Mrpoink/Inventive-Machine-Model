# Spectral stability + CES-optional readout (IMM-51 follow-on)

**Overall: `PASS`.** Adversarial: **`VERIFIED`**.  
Depends on fused shared RLS-Delta **PASS**.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits **banned**.

## Scorecard (2-seed mean)

| Lever | Verdict | Headline |
|-------|:-------:|----------|
| Spectral lemma (unit keys, β∈[0,2]) | **PASS** | max ‖I−βkkᵀ‖₂ ≤ 1; β>2 / non-unit > 1 |
| Unseen-law rollout drift (fused alone, no CES) | **PASS** | t4 path cos **0.987** / addr **0.958**; β=3 / non-unit collapse |
| CES optional known discrete only | **PASS** | known CES t1 **1.000**; unseen CES w/o law-id **0.000** |

Cold fused no-demos addr ≈ 0 (honesty ✓).

## Reading

Spectral stability of the fused recurrent write carries unseen-law rollout drift without CES. CES remains an optional known-law-id readout stabilizer — not required for unseen, and useless without discrete law-id.

## Reproduce

```bash
export PYTHONPATH=python
python3 python/experiment_spectral_stability_ces_optional.py --n-seeds 2
python3 python/verify_spectral_stability_ces_optional.py
```

## Artifacts

- `public/data/experiment_spectral_stability_ces_optional.json`
- `public/data/verify_spectral_stability_ces_optional.json`
- `python/experiment_spectral_stability_ces_optional.py`
- `python/verify_spectral_stability_ces_optional.py`
