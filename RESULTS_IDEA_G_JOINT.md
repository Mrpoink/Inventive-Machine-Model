# Results — joint \(g\) + attention decoder (Friday suggestion)

**Verdict: `G_JOINT_SEEN_WIN`**

Lineage: Friday → deterministic \(g(\text{compose})\rightarrow\) decoder space, joint with attention decoder.

## Wiki (mean, vocab=1000, peel 256×16, 2 seeds)

| Variant | seen | unseen |
|---------|------|--------|
| `free_emb` | 0.554 | 0.000 |
| **`compose_raw`** | **0.889** | 0.000 |
| `g_linear` | 0.884 | 0.000 |
| `g_mlp` | 0.880 | 0.000 |

\(g\) unique frac ≈ 1.0 (deterministic / injective on sampled ideas).

## Read

1. **Friday was right for seen conditioning:** tying the decoder to lattice compose (raw or linear/MLP \(g\)) beats a free idea `Embedding` by a lot (~0.89 vs ~0.55).  
2. **Invent still dead:** unseen = 0 under holdout-masked CE.  
3. Extra MLP/linear \(g\) ≈ identity compose here — geometry already in \(\mu+\sigma\); learned \(g\) not needed beyond compose for this bar.
