# Decoder problem — reframed

## Job
Turn **ideas** into **English surfaces** without becoming a free token LM.

```
idea state  →  decoder  →  English
```

## Inputs (allowed)
| Input | Role |
|-------|------|
| \(x = \mu_c+\sigma_s+\varepsilon\) | single idea (compose) |
| \(x_{1:T}\) | idea trajectory (after walks/middle) |
| optional addr \((c,s)\) | discrete idea id |

**Not allowed as the dynamical driver:** free `nn.Embedding(token)`.

## Outputs (levels)
| Output | Difficulty | Status |
|--------|------------|--------|
| **Address / lexicon label** | retrieval | **Works** (verified) |
| **Word given \(x\)** (vocab emit) | constrained translate | **Partial** — works with ablations |
| **Next wordpiece in a sentence** | fluency | **Open** — unconstrained ≈ plague |
| **Full string** | generation | **Out of scope for now** |

## Required properties
1. **Uses \(x\)** — zero/shuffle \(x\) must collapse quality  
2. **Lattice stays law** — decode doesn’t retrain μ/σ for every new surface  
3. **New word on known \((c,s)\)** — register + emit/encode still works  
4. **Doesn’t replace ICL** — new walks still need demos / maps  

## Already know

### Will work
- Factorized encode → lexicon (**addr emit**)  
- Frozen compose → addr/word with ablations (**constrained emit**)  
- `add_word` on known addr without μ/σ retrain  
- Hybrid: emit + Procrustes for maps  

### Won’t work (or plague)
- Causal LM that can ignore compose (free-emb twin)  
- Expecting seq+\(x_t\) attention to fix **last-addr** emit (single \(x\) wins)  
- Baking English syntax into μ  
- Task-topic AG probe as proof of **general** semantics (too narrow / label leak)  

### Still required for “general”
- **Meaningful** \((c,s)\) *without* leaking the eval task into assignment  
- **Fluent** emit: sequence-level English **conditioned on** \(x_{1:T}\), ablation-gated  
