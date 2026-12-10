# Generalization options suite

Overall: **`OPTIONS_SUITE_STOP_NO_BEST`** → verify **`OPTIONS_SUITE_VERIFIED_STOP`**

Tested every gap option with plague controls. **No verified best general-model combination.** Stopped per protocol (no prior-benchmark rerun).

## Gap results

### 0 — Decoder
| Opt | Result | Verdict |
|-----|--------|---------|
| **A addr→lexicon** | acc **1.0** | **WIN** (retrieval, not fluent LM) |
| **B idea-first** | addr acc 0.78 | OK but A cleaner |
| **C causal compose LM** | fails plague gate vs free-emb LM | **LOSE / plague risk** |

### 1 — Semantic lattice
| Opt | AG News acc | vs plague_random (~0.40) |
|-----|-------------|---------------------------|
| A structured | ~0.42 | tied |
| B cluster | ~0.42 | tied |
| C learned | ~0.40 | tied |
| plague_random | ~0.40 | — |

**Winner: none.** Your bet was right — plague comes back; assignment style does not buy real semantics here.

### 2 — Routing
| Opt | Result |
|-----|--------|
| **A Procrustes ICL** | acc@0.8 **0.85**; noise dead | **WIN** |
| B ModeMoE | fails wrong-mode gate | LOSE |
| C task heads | fails held without trained head | LOSE |

### 3 — Scale
| Opt | acc@0.8 |
|-----|---------|
| A wider vocab only | 0.30 |
| **B deeper middle** | **0.76** | **WIN** |
| C both light | 0.66 |

### 4 — Adaptation
| Opt | acc@0.8 |
|-----|---------|
| A ICL-only | 0.80 |
| B freeze+head | 0.61 |
| **C hybrid** | **0.88** | **WIN** |

## Permutation
Tried keepers: decoder **A** + routing **A** + scale **B** + adapt **C** (lattice none → fallback structured).

| Metric | Value |
|--------|-------|
| Held ICL | 0.92 (still works) |
| AG News | ~0.43 (still mediocre) |
| combo_ok | **false** |

## Stop
No general-model unlock. Partial keepers remain for the **controlled** stack only. Prior verified benches unchanged; not re-run.

Artifact: `public/data/experiment_generalization_options_suite.json`
