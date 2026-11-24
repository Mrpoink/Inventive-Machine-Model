# Controlled embeddings for idea motion

## Why
GloVe trajectories are mostly mush (see `RESULTS_GLOVE_TRAJECTORY.md`). We need token vectors where **movement is a defined law**, then map to ideas.

## Design (minimal)

**World state** = discrete idea address \(i_t = (c_t, s_t)\) on a lattice we own.

**Token emission** = many-to-one from idea: each address has a small drawer of surface forms.

**Embedding law** (known dynamics):
\[
x_t = \mu_{c_t} + \sigma_{s_t} + \varepsilon_t
\]
with a **known** transition \(P(i_{t+1}\mid i_t)\) (or residual \(\Delta\mu\) rule).

Properties we require (testable):
1. Encode recovers \((c,s)\) (address round-trip ≥ 0.95).
2. Middle trained on sequences recovers next address **above** the bigram of that known \(P\) only if we add longer context — and **matches** \(P\) under Markov data.
3. Hold out transitions → middle / counts behave as designed (leak-hardened).
4. Invent = unused \((c,s)\) with compose \(x=\mu+\sigma\) is on-manifold by construction.

**Interface to language:** idea-first decoder / constrained English embedder under synthetic compose law — **not GloVe geometry**. See `ENGLISH_EMB_UNDER_SYNTHETIC.md`.

## First experiment to ship
`experiment_controlled_emb_dynamics.py`: synthesize Markov idea chains → compose embeddings → verify trajectory structure (step cos / turns beat shuffle) → train middle → report recovery of known \(P\).
