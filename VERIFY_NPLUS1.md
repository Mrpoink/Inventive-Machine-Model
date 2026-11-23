# Independent reverify of N+1 claims

**Method:** Fresh seed base `999` (not the original 0/1). Local Python only — no external APIs.  
Harness: `python/verify_nplus1_claims.py` → `public/data/verify_nplus1_claims.json`  
Also requested: Cursor **Claude Opus** adversarial subagent on the same claims.

## Verdicts (fresh run)

| # | Claim | Verdict | Measured |
|---|--------|---------|----------|
| 1 | Wiki teacher tok\|compose ≥ 0.80 | **VERIFIED** | **0.862** |
| 2 | Wiki next-addr ~0.10–0.20 (not ≥0.40) | **VERIFIED** | **0.125** |
| 3 | Pipe ≈ addr ≪ teacher | **VERIFIED** | pipe **0.122** / addr **0.125** / teacher **0.862** |
| 4 | Residual: det≥0.70 & Wiki≤0.05 | **NOT VERIFIED** (strict) | det **0.678**, wiki **0.046** |
| 5 | Unseen invent ≈ 0 | **VERIFIED** | **0.0** |

Claim 4 fails only the 0.70 bar (0.678 mean across seeds; seed 999 was 0.725). Direction still holds: residual next-compose works on `det_nn`, fails on Wiki.

## Trustworthiness of prior N+1 conclusions

**Trustworthy:** teacher strong (~0.86–0.88), middle next-address is the bottleneck (~0.12–0.13), pipeline tracks address not teacher, invent remains 0 under holdout masking.
