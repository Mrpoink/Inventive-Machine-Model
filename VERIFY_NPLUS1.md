# Independent reverify of N+1 claims

Two independent local re-runs (no external APIs / no billed models beyond Cursor):

1. **Parent harness** — `python/verify_nplus1_claims.py`, seeds 999/1000  
2. **Claude Opus adversarial harness** — `python/verify_nplus1_claims_opus.py`, seeds 999–1004 + original scripts seeds 0/1  

Artifacts: `public/data/verify_nplus1_claims.json`, `verify_nplus1_opus_summary.json`, `verify_nplus1_opus_full.json`

## Opus verdicts (authoritative)

| # | Claim | Verdict |
|---|--------|---------|
| 1 | Wiki teacher tok\|compose ≥ 0.80 | **VERIFIED** (seed-fragile; mean ~0.83) |
| 2 | Wiki next-addr ~0.10–0.20, not ≥0.40 | **VERIFIED** (mean ~0.15) |
| 3 | Pipe ≈ addr ≪ teacher | **VERIFIED** (wrong-addr → token acc = 0) |
| 4 | Residual: det≥0.70 & Wiki≤0.05 | **INCONCLUSIVE** (det OK; Wiki straddles 0.05) |
| 5 | Unseen invent ≈ 0 | **VERIFIED** (**by construction** of holdout mask) |

## Bugs Opus found (real)

1. **Holdout leak into Loop2 MSE / Loop3 address CE** (Loop1 was masked). Fixing barely moves headlines; hurts “unseen addr” on det_nn.
2. **Loop3 teacher drawer mask uses gold next address** → “0.89 drawer teacher” is mostly the mask (unmasked ~0.41–0.43).
3. Original scripts **do not seed torch / DataLoader** → prior JSON not bit-reproducible.
4. Doc was **wrong** that weak det_nn discrete addr (~0.17) is geometry mismatch — it’s **undertraining** (reaches ~0.67–0.80 at 32 epochs).

## What still stands vs what’s overstated

| Prior slogan | After Opus |
|--------------|------------|
| Teacher strong (~0.88) | Numbers OK, but **near-tautological**: gold-address drawer lookup **beats** the trained teacher |
| Middle is the bottleneck | Numerically true; middle **collapses to train-mode address** (~99% of preds) and loses to a count bigram |
| Residual fails Wiki | Qualitatively robust; strict ≤0.05 bound is seed-fragile |
| Invent = 0 | True **because we never train holdout targets** — not evidence about invention |
| Scale middle → lift addr | **MIDDLE_SCALE_NO_GAIN** (~0.13→0.14); matches collapse diagnosis |

## Middle scale-up (this session)

`experiment_nplus1_middle_scale.py`: gru128 / gru256 / tf×4 → Wiki addr **0.133 / 0.134 / 0.138**. No real gain.

## Follow-up fixes applied to loop scripts

After [Opus reverify N+1 claims](bc-4559e69e-66dc-5774-93e9-07cb63a1921e):
- Loop2 middle MSE and Loop3 address CE are **holdout-masked** (match Loop1).
- All three loops **seed torch / numpy / DataLoader**.
- Loop3 reports `tok_teacher_unmasked_seen` alongside gold-drawer-masked teacher.
