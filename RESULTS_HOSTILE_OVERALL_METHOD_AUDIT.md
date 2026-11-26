# Hostile overall method audit (IMM-53)

**Overall: `HOLDS_SCOPED`.** Soft general-model claims: **`INVALIDATED`.**  
`is_general_model=false`. Scoped `public_beat_claim=true` only for IMM-49 half_icl.  
Hard arithmetic fails: **none.** Fishy framing / scaffold overuse: **many.**

Full store report (canonical): Project store  
`docs/hostile-overall-method-audit.md` + `.json`.

## Headline

| Bucket | Result |
|--------|--------|
| Hard fails (scoped recompute) | `[]` |
| Soft general / open / free-emit / open-naming / query-only-\(k\) | **INVALIDATED** |
| Wholesale “method is fake” | refused |
| Named scaffolds | **22** |
| Live verifies | RLS / spectral / public-best / rails-sticks → VERIFIED |

## What still holds

- Constrained lattice + typed-law spine under honest scope
- Clean public continuity (all_sup bit-match; walks fair; leak +0.017 refused)
- Scoped half_icl closed-form improve (ridge/SM-RLS/fused ≫ Procrustes; TF meta-ICL 0)
- Fused `(S,P)` peers ridge ICL + seq-Delta coding; cold naming hole open
- Spectral unit+β≤2 lemma; CES optional needs law-id; unseen continuous CES→walks already FAIL

## Top fishy

1. PUBLIC_BEAT vs dead TF half_icl=0 — real lift is vs Procrustes +0.172  
2. Fused−ridge = 1/128 episode noise-scale oversell  
3. “Unseen law” = synthetic hold-out, not open English  
4. Composed “free emit” is law-conditioned CES  
5. Tall scaffold stack; anneal only 2/5  

## Artifacts

- `python/verify_hostile_overall_method_audit.py`
- `public/data/verify_hostile_overall_method_audit.json`
- `public/data/hostile_overall_method_audit_numbers.json`
- `VERIFY_HOSTILE_OVERALL_METHOD_AUDIT.md`
