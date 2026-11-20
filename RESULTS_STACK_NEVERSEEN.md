# Never-seen + spawn on Steps 1–5 stack

```bash
cd python && python3 experiment_stack_neverseen.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_stack_neverseen.json`  
Verdict: **`STACK_NEVER_SEEN_MIXED`** (`beats_rotate: false`)

## Protocol
- Stack: codebook → discrete `(c,p)` LM → `e=μ+σ` → NN `tok_emb`
- Hold out ~25% of `(c,s)` from **LM targets only** (loss masked)
- `geometry_all`: fit codebook on all prototypes  
- `train_only`: fit codebook without held-out prototype rows  
- Spawn: new `μ`, reuse `σ`; encode/recon on new cabinet points

## Means (typical)

| Check | Result |
|-------|--------|
| Seen next-token | **~0.85** |
| Holdout next-token | **~0.01–0.06** (≈ chance / fails) |
| Holdout − rotate | **negative** (does **not** beat rotate rule) |
| Spawn Idea hit | **1.00** |
| Spawn recon cosine | **~0.95–0.98** |

## Reading
1. **Decode path works on seen addresses** — full stack is usable for in-catalog prediction.  
2. **Never-seen invention still fails** under honest masking — same conclusion as the old audit: the LM does not emit held-out `(c,p)` just because drawers are shared.  
3. **Spawn geometry works** — new cabinet + shared drawers compose/encode cleanly; that’s catalog expansion, not sequence invention of held-out answers.
