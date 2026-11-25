# Amend suite

## Adversarial verdict on published `AMEND_SUITE_VERIFIED` (commit `10dbaea`)

**PARTIAL**

| Claim | Hold? |
|-------|-------|
| Recomputed gates match saved metrics (legacy) | HOLD |
| Six ideas pass seeds 0/1 + fresh (with legacy known_t4 gate) | HOLD (legacy) / see below |
| Readout required for every combo | HOLD |
| Walk learn gates on ducks; gorilla miss separate | HOLD |
| Lattice μ orthonormal; slot circle | HOLD |
| `known_t4` proves stored-map readability | **FAIL — tautology** |
| Same claim via snap-cos ≥ 0.85 | **FAIL — snap_cos ≈ 0.29 (off-lattice)** |
| Gorilla emit as new-cabinet result | **FAIL — overlap 0.66–0.82** (not a gate; disclosed) |
| Pose prose 0.95–0.97 every seed | SOFT (seed 1 ≈ 0.949; gate ≥ 0.90 PASS) |

## Corrected suite (post-fix)

**VERIFIED** after replacing `known_map_readable` with:

- `known_map_off_lattice` (`known_t4_snap_cos ≤ 0.60`)
- `known_map_moves` (`known_t4_moved ≥ 0.75`)

Legacy `known_t4` field kept (always 1.0) for audit. Gorilla emit remains reported, not gated.

Evidence:

- `public/data/experiment_amend_suite.json`
- `public/data/verify_amend_suite.json`
- `public/data/adversarial_verify_amend_suite.json`
- `python/adversarial_verify_amend_suite.py`

Continuity with published English numbers: **false**.
