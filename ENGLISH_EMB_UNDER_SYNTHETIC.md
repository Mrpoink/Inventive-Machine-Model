# English under synthetic embedding constraints (no GloVe geometry)

## Decision
Do **not** use GloVe (or any co-occurrence embedding) as the motion space.  
English must **live on** the controlled lattice, not the other way around.

## Synthetic constraints to preserve
1. **Compose law:** \(x = \mu_c + \sigma_s + \varepsilon\)
2. **Address invertibility:** nearest-catalog encode recovers \((c,s)\) (≥ 0.95)
3. **Motion is on addresses:** \(P(a'|a)\) or mode-gated \(f\) — not corpus stats
4. **Drawers:** many surface tokens → one idea address (independent \(\varepsilon\))
5. **Invent on-manifold:** unused \((c,s)\) still has a legal \(x=\mu+\sigma\)
6. **Gap policy (Loop 11 target):** abstain / low conf when a mode or region has no demos

## English interface (allowed)

### Path A — Idea-first decoder (preferred)
1. Keep synthetic \(x\) / lattice as the only dynamical embedding.
2. Pair controlled idea streams with English strings (templates or curated parallel text).
3. Train **decoder only:** \((c,s)\) or \(x\) → wordpiece / word.
4. Train **encoder (optional):** English span → \((c,s)\) / \(x\), with round-trip loss to catalog.
5. Never train next-token in raw English vector space as the idea middle.

**Test:** encode English → address → decode; motion still evaluated in lattice / \(f\).

### Path B — Constrained English embedder
Learn \(E(\text{token})\) **forced** to stay near a compose point:
\[
\mathcal{L} = \|E(w) - (\mu_{c(w)}+\sigma_{s(w)})\|^2 + \text{CE}(c,s\mid w)
\]
Assign \((c,s)\) by lexicon / clustering **we choose**, not by GloVe NN.  
Motion middle still sees compose-space vectors, not free \(E(w)\).

### Path C — Rejected
- Align lattice to GloVe / use GloVe trajectories as \(x_t\)
- “Finetune GloVe until it looks compositional” as the dynamics substrate

## Hardening ↔ English
| Synthetic lesson | English implication |
|------------------|---------------------|
| Sparse demos unlock a mode | New sense/word needs thin parallel demos in lattice, not a definition alone |
| Half-coverage invents within mode | Partial lexicon for a cabinet can extend to unused slots of that cabinet |
| Duck-only confident gorilla = fail | Unknown English region → abstain / ask for demos, don’t invent a walk |

## Near-term research slices
1. **Lexicon map:** hand or rule-assign a small English vocab to \((c,s)\) drawers.
2. **Toy parallel corpus:** sample lattice chains → render English via templates.
3. **Round-trip gate:** EN→addr→EN and addr→EN→addr ≥ thresholds before claiming “English embeddings.”
4. **Port Loop 10b / 11:** same duck/gorilla tests where “English surface” labels modes but \(x\) stays synthetic.

## Loop 12 status
Toy Path A **implemented and gated** (`ENGLISH_RT_PASS` ~0.96 round-trip).  
Graded conf **OK** (withhold gorillas, answer ducks; soft≠fake credit).  
ICL **PASS** with masked query-\(z\) + adversarial support labels.  
See `RESULTS_CONTROLLED_LOOP12.md`. Still not Wiki-scale English.

## GeometryTokenizer
Package `python/geometry_tokenizer/` — compose-law tokenizer with self-check gates.  
See `GEOMETRY_TOKENIZER.md`. Re-verified in `VERIFY_CONTROLLED_RECENT.md`.

## Non-goal this phase
Beat Wiki LM. Prove English can **wear** the synthetic geometry without becoming GloVe mush.
