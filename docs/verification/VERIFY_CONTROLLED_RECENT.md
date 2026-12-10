# Adversarial re-verify — recent claims

Fresh run: `python3 verify_controlled_recent_claims.py`  
Artifact: `public/data/verify_controlled_recent_claims.json`

## Overall: `RECENT_CLAIMS_VERIFIED`

| Block | Result |
|-------|--------|
| GeometryTokenizer self-check | **PASS** |
| Sparse demos (L10b gates) | **PASS** |
| Uncertainty + graded conf (L11) | **PASS** |
| ICL label-sensitive (L12) | **PASS** |

Re-ran gates; did not trust prior JSON alone.
