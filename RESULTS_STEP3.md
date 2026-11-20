# Step 3 — Idea-language `e = μ_c + σ_p` as LM input

```bash
cd python && python3 experiment_step3.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_step3.json`  
Verdict: **`STEP3_PASS` (4/5 claims)** — serialization works; LM advantage over raw **not** shown yet.

## Design under test
1. Fit Step 2 codebook.  
2. Encode noisy sequence features with **joint** `(c,p)`.  
3. Serialize as **`e = μ_c + σ_p`** (deterministic machine language).  
4. Tiny causal LM predicts next **codebook-native** token id from the `e` sequence.  
5. Controls: **raw** noisy features; **oracle_e** from true `(c,p)` compose.

## Means (5 seeds)

| Scale/world | encode tok | roundtrip cos | LM idea_e | LM raw | LM oracle_e | Δ (e−raw) |
|-------------|-----------:|--------------:|----------:|-------:|------------:|----------:|
| S/additive | ~1.00 | ~0.94 | 0.59 | **0.84** | 0.59 | −0.25 |
| S/slot_dominates | 1.00 | ~0.98 | 0.86 | 0.85 | 0.86 | +0.01 |
| M/additive | 1.00 | ~0.95 | 0.77 | **0.83** | 0.77 | −0.06 |
| M/slot_dominates | 1.00 | ~0.97 | 0.42 | 0.39 | 0.42 | +0.03 |

## Reading
1. **`(c,p) → e=μ+σ` works as an encoder language:** token recovery ~1.0, round-trip cosine high, `idea_e` LM ≈ `oracle_e` LM (encode isn’t the bottleneck).  
2. **That does not yet make a better LM surface than raw** on these rotate-heavy walks — raw often wins. So the machine language is faithful; the **horizontal model isn’t benefiting** (yet) vs bypassing to raw features.  
3. Next levers (not done here): discrete `(c,p)` embeddings / concat `[μ;σ]` / richer tasks than slot-rotate / larger LM.
