# Step 4 — horizontal LM in Idea language only

```bash
cd python && python3 experiment_step4.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_step4.json`  
Verdict: **`STEP4_PASS`**  
**No raw `<tok_emb>` channel** — product path is Idea language only.

## Inputs
| Channel | Meaning |
|---------|---------|
| `idea_e` | \(e=μ_c+σ_p\) from joint encode of noisy features |
| `oracle_e` | same compose from gold `(c,p)` |
| `discrete` | `Emb(c)+Emb(p)` from encoded factors |
| `discrete_oracle` | same from gold factors |

## Means (next codebook token acc, 5 seeds)

| Scale/world | idea_e | discrete | disc oracle | “rotate” in cb-ids* |
|-------------|-------:|---------:|------------:|--------------------:|
| S/additive | 0.62 | **0.84** | 0.84 | ~0.08 |
| S/slot_dominates | 0.87 | **0.87** | 0.87 | ~0.28 |
| M/additive | 0.80 | **0.85** | 0.85 | ~0.26 |
| M/slot_dominates | 0.65 | **0.86** | 0.86 | ~0.27 |

\*Codebook id permutation means naive `(s+1)` in index space ≠ world rotate; low rotate bar is expected. LM still learns the real mapped dynamics (~0.85).

## Reading
1. **Continue with the method:** an LM can run **only** on Idea language and hit ~0.84–0.87 next-token.
2. **Discrete `(c,p)` ≥ continuous `e=μ+σ`** here — factor embeddings are a strong LM surface.
3. Encoded ≈ oracle for discrete → encode isn’t blocking Step 4 on these worlds.
