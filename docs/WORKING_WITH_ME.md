# Working with me (project owner preferences)

This document is for **future agents and collaborators**. I often struggle to phrase intent in the exact words models expect. Prefer **interpreting the goal**, restating it as a falsifiable claim, then acting — over waiting for perfect wording.

---

## How I communicate

- I think in **options, hunches, and pushback**, not always in ticket form.  
  “I think X but maybe Y” usually means: give a short recommendation, then **run the test** if I said go / do it / try it.
- I am a **whiteboard person**. When architecture is unclear, give a **hard numerical example**: shapes, first few dims, what each tensor *means* — not only equations.
- I will say things like “we have to be doing something wrong” when a result looks too good. Treat that as an order to **adversarially verify**, not as vibes.
- Short, pointed answers work better than long essays. Lead with the **verdict**, then the evidence.
- I may jump topics (decoder → semantics → transfer). Track the **spine** of the project and say what still fits vs what would break it.

### Phrases that usually mean “execute”

| I say something like… | You should… |
|----------------------|-------------|
| “Go for it” / “Go ahead” / “Try it” / “Do the training” | Implement + run + **verify claims** |
| “Test all of these” / “Run these in the same fashion” | Suite with arms, gates, verify script |
| “Verify” / “adversarially verify” | Separate verify pass; traps; ablations; no trust of raw printouts |
| “What does this mean / does it help?” | Interpret against the goal of a **general model**, not hype |
| “Where does this leave us?” | Status + holes left + recommended next lever |

### Phrases that usually mean “advise first”

| I say… | You should… |
|--------|-------------|
| “Do you think…?” / “What should we tackle first?” | Clear recommendation + why; don’t start a long run unless I say go |
| “How does X work?” | Explain the stack plainly; offer the next experiment only if natural |

---

## How I want experiments to go

1. **State a falsifiable claim** (PASS/FAIL/PARTIAL with numeric gates).
2. **Run the experiment**; save JSON under `public/data/`.
3. **Verify** with a script that re-checks gates (and traps: shuffle, zero-out, noise demos, plague controls).
4. **Report** verdict + what it does / doesn’t buy for a general model.
5. **Commit + push** so I can pull locally.

### Fairness & honesty (non-negotiable)

- Matched budgets / same vocab / same eval when comparing arms.
- If speed or accuracy looks miraculous, **assume a confound** and tear it down (see harsh fairness vs mean-pool vs attention).
- Prefer `PASS` / `FAIL` / `PARTIAL` over marketing language.
- Keep **ablations**: zero-\(x\), shuffle-\(x\), noise ICL demos must collapse when the claim is “geometry-coupled.”
- Do **not** quietly switch to free token embeddings as the motion space \(x\). Conventional embeddings may label drawers; they must not become \(x\).

### Architecture discipline

- Spine to protect: **compose \(x=\mu_c+\sigma_s+\varepsilon\)** → **motion middle** → **emit from \(\hat y\)** (mix-train), with semantics as **clothing** (word→\((c,s)\)).
- Stack improvements; don’t throw away a verified piece to chase a familiar Transformer baseline unless I explicitly ask to abandon the spine.
- Conquer holes **one at a time**, then combine best options and re-verify.

---

## Decision defaults (when I’m ambiguous)

| Ambiguity | Default |
|-----------|---------|
| Emit vs better lexicon next | **Emit first** (constrained multi-step; keep ablations) |
| GloVe / co-occur role | **Labeler only**, never GloVe-as-\(x\) |
| “Is this a general model?” | **No**, until holes in status doc are closed — say so plainly |
| Unverified claim in chat | Don’t leave it; verify or mark **unverified** |
| New Project / this research repo | Work on `main`; push; no PR unless I ask |

---

## What frustrates me (avoid)

- Declaring victory from a training curve without gates.
- Softening a FAIL into a soft win.
- Huge scaffolding for a feature I didn’t ask for.
- Asking me to paste secrets into chat.
- Estimating calendar time instead of technical difficulty.
- Ignoring my whiteboard ask and answering only in prose.

---

## What helps me a lot

- “Here’s the claim → here’s the number → here’s the trap that failed/passed.”
- One concrete sample (word, address, \(x[:8]\), \(y[:8]\), \(\hat y[:8]\), emitted word).
- Explicit **holes left** after every push.
- Restating my messy intent in one clear sentence before running.

---

## One-sentence contract for agents

**Interpret my intent generously, make it falsifiable, run the fair test, verify adversarially, protect the compose→motion→emit spine, and tell me straight what still blocks a general model.**
