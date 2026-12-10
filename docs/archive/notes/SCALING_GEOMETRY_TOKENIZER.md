# Scaling GeometryTokenizer toward GloVe-scale coverage (without melting the machine)

**Goal:** many English surfaces, same compose law.  
**Non-goal:** train a dense co-occurrence table like GloVe and hope motion appears.

GloVe-400k×300d ≈ 0.5GB float32 — RAM isn’t the main fire. The fire is (a) free \(d\)-vectors per word fighting our geometry, (b) materializing huge \(C\times S\) catalogs for naive NN, (c) full-corpus co-oc counts.

## Design that stays cheap

### 1. Factorize storage (already our law)
Store only:
- \(\mu\in\mathbb{R}^{C\times d}\), \(\sigma\in\mathbb{R}^{S\times d}\)
- lexicon: `word_id → (c, s)` as two uint16/uint32 columns

Embed on the fly: \(x=\mu_c+\sigma_s\) (+ optional \(\varepsilon\)).  
**Cost:** \(O((C+S)d + V)\) not \(O(Vd)\) free rows or \(O(CSd)\) unique codes.

| Scale | Example | RAM ballpark |
|-------|---------|----------------|
| Toy | C=8, S=4, V=64, d=32 | trivial |
| Mid | C=4k, S=64, V=200k, d=64 | \(\mu+\sigma\) ~1MB; lexicon ~few MB |
| GloVe-ish cover | C=8k, S=128, V=400k, d=128 | \(\mu+\sigma\) ~8MB; lexicon ~tens of MB |

### 2. Never NN over full \(C\times S\) at scale
Two-step encode:
1. nearest \(\mu_c\)
2. nearest \(\sigma_s\) on residual \(x-\mu_c\)

Same compose geometry; \(O(C+S)\) not \(O(CS)\).

### 3. Grow the lexicon without re-embedding the world
- **Cabinets** = coarse ideas (senses / synsets / clusters you choose).
- **Slots** = shared variants (tense, register, spelling…).
- New word = assign \((c,s)\), not a new free vector.
- New meaning = new cabinet (or new slot), still compose.

Assignment sources that stay cheap (pick one ladder):
1. Hand / rule lexicon (toy → domain)
2. Frequency lists + WordNet/synset IDs → cabinet buckets
3. Small supervised classifier: wordpiece → \((c,s)\) on a **sample**, freeze lattice
4. Optional: cluster *assignment features* (counts, characters) — still **don’t** use those features as motion \(x\)

### 4. Subwords without BPE mush
Keep geometry on **idea addresses**. Subwords are only a **route to \((c,s)\)**:
- hash / unigram pieces → vote or MLP → \((c,s)\)
- unknown word → piece votes → best cabinet; slot = morph bucket  
Still emit \(x=\mu+\sigma\), never a free unk vector as dynamics state.

### 5. What not to do
- Train GloVe/word2vec and “align” as the motion space  
- Store 400k independent \(d\)-vectors updated by SGD every step  
- Build dense co-oc matrix for Wikipedia  
- Brute-force NN over millions of compose points every token

### 6. Build ladder (compute-honest)
| Step | V | Work | Gate |
|------|---|------|------|
| A | 1k | frequency list → cabinets | round-trip ≥ 0.95 |
| B | 20k | + synsets / morph slots | two-step encode = catalog encode |
| C | 100k–400k | shard lexicon on disk; mmap ids | same gates; peak RAM &lt; few GB |
| D | open text | EN→addr→motion still on \(x\) | port L10b/11/12 on real strings |

### 7. Motion middle cost
Middle sees \(x\in\mathbb{R}^d\) only. Vocab size does **not** grow the Middle. Only lexicon lookup + compose do — both cheap.

## Bottom line
Comparable **coverage** to GloVe = big word→\((c,s)\) map + small factorized \(\mu,\sigma\).  
Comparable **geometry** = keep compose; never promote co-occurrence vectors to \(x\).

## Scale-loop evidence (see `RESULTS_GEOMETRY_TOKENIZER_SCALE.md`)
- **Naive** mid packing @ 50k (CS=65k, fat σ): encode collapses (~0.27 hit).
- **Fixed** packing @ **400k** (CS≈33k, d=128, small σ/ε): **PASS** (~8 µs/tok).
- **Stress** dense CS=524k @ 400k: collapses again (~0.14).  
Limitation is **address density / σ**, not V.
