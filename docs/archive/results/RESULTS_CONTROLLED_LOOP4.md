# Loop 4 / 4b — Idea noise + recompute next (user proposal)

**Policy:** no PASS without adversarial checks (off-pattern / shuffle / oracle / non-vacuous n).

## Does your idea make sense?
Yes. Restated: nudge the input idea \(x' = x+\delta\) (small), **recompute** the lawful next \(y' = f(x')\), train \(g(x')\approx y'\). That teaches local motion features (walk/quack) instead of memorizing discrete edges—without δ large enough to mode-collapse.

## Loop 4 (discrete Markov) — `IDEA_NOISE_INVENT_FAIL`
Primary invent = **off-ring** withheld edges.
- Eval \(n_{\text{held}}\) was **2–4** (vacuous).
- Even **ceiling** (train with those edges) scored **0** — \(P\) has almost no off-ring mass, so recomputed targets never teach off-ring moves.
- On-ring scores ~0.89 ≈ hardcoded oracle (Loop3 confound again).

**Not a fair test of the proposal** in that world.

## Loop 4b (continuous flow \(f\)) — fairer test
Known map \(x_{t+1}=f(x_t)\) (normalized linear). Hold out half of input space (PCA half-space, \(n=7600\)).

| Condition | Held cos | Adversarial |
|-----------|----------|-------------|
| Plain (no aug) | **~1.000** | generalizes to held region |
| Idea-noise + recompute \(f(x')\) | **~1.000** | **no gain vs plain** |
| Shuffle targets after recompute | **−0.37** | control **dead** (fixed bug) |
| Identity baseline | ~0.85 | not explaining 1.0 |
| Mean baseline | ~0.32 | |

**Verdict: `FLOW_NOISE_FAIL`** for “noise aug unlocks invent” (no lift over plain).

**Verified side-finding (not noise-specific):** when \(f\) is a real global pattern, training on seen regions **does** generalize to held regions; shuffle dies. Noise wasn’t necessary for this simple \(f\).

## Takeaway
1. Your training idea is coherent; discrete ring world can’t stress it (no off-pattern mass).
2. On a continuous global \(f\), pattern learning works; **clamped idea-noise didn’t add invent power**.
3. Next: harder \(f\) (nonlinear / multimodal “duck vs gorilla” features) where plain fails held and noise+recompute might reveal distinguishing motion cues—or change shape so local δ flips which mode of \(P\) is correct.
