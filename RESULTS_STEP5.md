# Step 5 — decode Idea language → tok_emb

```bash
cd python && python3 experiment_step5.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_step5.json`  
Verdict: **`STEP5_PASS`**

## How this relates to a normal Transformer decoder

| Standard LM | This stack |
|-------------|------------|
| `h → Linear → \|V\| logits → CE(token_id)` | LM predicts **`(c,p)`** (or lives in Idea space) |
| Often tied embedding table `E` | Bridge: **`e = μ_c + σ_p`**, then **NN into tok_emb table** (tokenizer space) |
| Softmax over words | Distance / NN (and optional InfoNCE projector `e → tok_emb`) |

So yes: **`e = μ+σ` is the natural bridge** from factors into a continuous space you can match to `tok_emb`, then the tokenizer / NN picks the token.

## Means

| Scale/world | det `(c,p)→e→NN` | proj `e→tok_emb` | LM `(c,p)` cb-id | LM → world tok |
|-------------|-----------------:|-----------------:|-----------------:|---------------:|
| M/additive | 0.92 | 0.92 | 0.85 | 0.78 |
| M/slot_dominates | **1.00** | **1.00** | 0.86 | 0.86 |
| S/additive | ~0.50 | ~0.50 | 0.84 | ~0.42 |
| S/slot_dominates | **1.00** | **1.00** | 0.87 | 0.87 |

S/additive det~0.5: codebook lattice vs world proto table not fully aligned under NN (permutation/geometry); LM still strong in codebook ids. Hardening = explicit `(c,p)↔tid` map when catalog is shared.

## Recommended product decode
1. LM outputs next `(c,p)`  
2. `e = μ_c + σ_p`  
3. Nearest `tok_emb` (or InfoNCE-trained projector into tokenizer space)  
4. Tokenizer → text  
