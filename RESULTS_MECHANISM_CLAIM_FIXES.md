# Mechanism-claim fixes (IMM-54 review, Section 8)

**Verdict: `4 SURVIVE · 6 FALSIFIED · 3 VOID`.** Adversarial re-verification caught **9 of 9** re-injected defects.

Every fix asked for in Section 8 of the IMM-54 review ([#41](https://github.com/Mrpoink/Inventive-Machine-Model/pull/41)) is implemented. 18 of 19 fix gates and 16 of 17 protocol gates pass.

**Survives.** Two mechanisms hold in restated form:
- One textbook update rule, normalized RLS, serves half_icl and coding, and its P does measurable work on coding.
- The unit-key Householder write is stable on a linear law whose transitions are in the demos.

**Falsified.**
- A fair Transformer does not score zero on half_icl: it scores 0.572.
- The spectral bound is neither sufficient nor necessary for stable rollouts.
- Stable rollouts die on a nonlinear law and when the query's chain is withheld from the demos.
- The contractive-ES recipe loses to a law-id point MLP by 20 points and scores 0 on unseen cabinets.

**Void under the pre-registered rule.**
- The half_icl IMM beat: IMM-49's Procrustes row cannot be reproduced, because that fit is numerically ill-posed.
- Both gorilla claims: the now-wired anneal moves σ by less than half the required amount.

Neither void would stand without the rule. The half_icl winner is a textbook arm, and both IMM arms score 0.000. Gorilla transfer falls to 0.23 once held cabinets get their own σ, and to 0.04 with longer training.

Gates, thresholds and mutation tests were committed in `440960f` (Nov 25, 8:47 PM EST) before any evaluation seed ran through the fixed code. Seeds 0 and 1 are the published seeds. Seeds 2 and 3 are blind and were first run by the committed scripts. Seed 100 was used for debugging only. A gate passes only if it passes on the pooled seeds 0–3 and on the blind seeds 2–3 alone. Any failed protocol or fix gate voids every claim in its experiment. Intervals are Wilson 95%; paired comparisons use exact McNemar tests.

## Claims

Each original claim is restated under its fix. Values are pooled seeds 0–3 / blind seeds 2–3. Every gate value is in `summary.json`.

| Claim (review §8 item) | Gate | Pooled / blind | Verdict |
|---|---|---|---|
| HALF-ICL-IMM-BEAT: an IMM arm beats the fair Transformer (1) | Validation winner must be IMM, margin ≥ 0.05, McNemar p < 0.05 | Winner is textbook (NRLS), so the margin gates are empty. Protocol gate HI-P1 failed | **VOID** |
| TF-SCORES-ZERO: a fair Transformer scores ≈ 0 (1) | Best fair peer acc@0.8 ≤ 0.05 | 0.572 / 0.555 | **FALSIFIED** |
| FUSED-PEERS-RIDGE (2) | \|NRLS − ridge\| acc@0.8 ≤ 0.03 | 0.018 / 0.016 | **SURVIVES** |
| FUSED-CODING (2) | Nest ≥ 0.85, state ≥ 0.80, strict polarity ≥ 0.90 | 1.000 / 1.000 on all three | **SURVIVES** |
| FUSED-P-SERVES-CODING (2) | Live P gains ≥ 0.02 (p < 0.0125) and loses ≤ 0.02 | +0.085, p = 4e-14 / +0.076, p = 5e-7; worst metric 0 | **SURVIVES** |
| SPECTRAL-HOUSEHOLDER-STABLE (3) | Unit-key β = 1: t4 ≥ 0.75, path cos ≥ 0.85, margins ≥ 0.15 | t4 0.977 / 1.000; path cos 0.904 / 0.911; margins ≥ 0.79 | **SURVIVES** |
| SPECTRAL-BOUND-SUFFICIENT (3) | Every in-bound β: t4 ≥ 0.75 | Worst 0.016 / 0.020 (β = 2) | **FALSIFIED** |
| SPECTRAL-NONLINEAR-LAW (3) | Parity gait: t4 ≥ 0.75 | 0.115 / 0.148 | **FALSIFIED** |
| SPECTRAL-UNCOVERED (3) | Chain withheld: t4 ≥ 0.75 | 0 / 0 | **FALSIFIED** |
| CES-RECIPE-ATTRIBUTION (4) | Candidate − law-id point ≥ 0.05 | −0.199 / −0.200 | **FALSIFIED** |
| CES-REPLACES-HARD-LAW (4) | t4 ≥ 0.75 on held cabinets and on held slots | Held cabinets 0 / 0; held slots 0.814 / 0.806 | **FALSIFIED** |
| GORILLA-TRANSFER (5) | Held cabinets, full address ≥ 0.95 | 0.998 / 0.996; fix gate GO-F4 failed | **VOID** |
| GORILLA-ANNEAL (6) | Same, after the live anneal | 0.998 / 0.996; fix gate GO-F4 failed | **VOID** |

## 1. half_icl labelling: ridge is not IMM

**Was invalid (review §2.1).** IMM-49 reported `best_imm` as the best of Procrustes, ridge, delta-LMS and sequential delta-LMS. All four are textbook regression, and the winner was ridge; OLS through pinv gives the same 0.727. The best arm was read off the test episodes, and demos could share the query's address.

**Fix.**
- **Family follows from components.** Every arm declares the components it uses at inference. It counts as "imm" only if one of them is an IMM component: lattice snap, law bank, invent/bind or μ birth. Ridge, Procrustes, NLMS, RLS and kNN copy are textbook.
- **The IMM family is not empty.** Two IMM arms were added: ridge followed by lattice snap, and a law bank that applies whichever train-walk map best fits the demos.
- **Selection never sees held rows.** The best arm is picked on validation episodes, built from fresh maps on train-split rows of one train walk. Held rows are never used for selection or training.
- **Honest episodes.** Held episodes drop every demo that shares the query's x- or y-address.
- **Reporting.** acc@0.8 and addr_acc come with Wilson intervals. The suite is renamed "synthetic-lattice walks keyed by English words".

| Honest held episodes (1,024 queries) | Family | Validation acc@0.8 | Honest acc@0.8 | Honest addr_acc |
|---|---|---|---|---|
| `nrls_fused_fixed` (validation winner) | textbook | 0.732 | **0.695** [0.666, 0.723] | 0.313 [0.286, 0.343] |
| `sm_rls_imm51_fused` | textbook | 0.725 | 0.688 [0.658, 0.715] | 0.315 [0.288, 0.345] |
| `ridge` | textbook | 0.714 | 0.678 [0.648, 0.706] | 0.295 [0.268, 0.324] |
| `delta_lms` | textbook | 0.668 | 0.608 [0.578, 0.638] | 0.233 [0.209, 0.260] |
| `seq_delta_lms` | textbook | 0.636 | 0.584 [0.554, 0.614] | 0.180 [0.157, 0.204] |
| `procrustes` | textbook | 0.588 | 0.543 [0.512, 0.573] | 0.218 [0.194, 0.244] |
| `knn_copy` | textbook | 0.043 | 0.027 [0.019, 0.039] | 0.000 [0.000, 0.004] |
| `ridge_lattice_snap` (best IMM arm) | imm | 0.000 | 0.000 [0.000, 0.004] | 0.295 [0.268, 0.324] |
| `law_bank_train_walks` | imm | 0.000 | 0.000 [0.000, 0.004] | 0.007 [0.003, 0.014] |
| Best fair Transformer (`lsa3_fresh`, §2) | transformer | 0.647 | 0.572 [0.542, 0.602] | 0.102 [0.085, 0.122] |

- **The winner is textbook.** NRLS wins validation. It beats the best fair Transformer by **+0.123**, right on 126 queries where the Transformer is wrong and never the reverse (p = 2e-38). On the blind seeds the margin is +0.121 (62 against 0).
- **No IMM component helps.**
  - Lattice snap scores 0.000 on acc@0.8. The targets \(Wx\) lie off the lattice, so snapping pulls every prediction away from them. The snap also leaves the address unchanged: its addr_acc equals ridge's 0.295.
  - The law bank scores 0.000 because held walks have maps that no train walk shares.
  - Invent/bind and μ birth create and name cabinets. A regression episode has no step for them, so they get no arm.
- **Same-address demos inflated copying.** IMM-49's episodes on seeds 0–1 hold 20 demos that share the query's address, in 18 of 128 episodes. kNN copy scores 0.098 on IMM-49-style episodes against 0.027 on honest ones.
- **Every arm reads the demos.** Given noise demos or another walk's demos, every arm scores 0.000.
- **Selection is clean.** No held row is used for selection or training, and no honest demo shares the query's address.

**Verdict.** HALF-ICL-IMM-BEAT is **VOID**: protocol gate HI-P1 failed, because IMM-49's published Procrustes row does not reproduce (maximum difference 0.047).
- **Procrustes is ill-posed here.** It fits a rank-32 map in 64 dimensions, so 32 directions of its rotation are set by round-off. Numerically equivalent SVD routes, or a 1e-12 perturbation of the demos, move its acc@0.8 by up to 0.047 and its addr_acc by up to 0.109. Ridge does not move under the same perturbation.
- **The world and episodes are the published ones.** Ridge, delta-LMS and sequential delta-LMS reproduce the published rows to 6e-8.
- **The claim also fails its own gates.** The validation winner is textbook, and the best IMM arm trails the fair Transformer by 0.572 (0 against 586 discordant).
- **What holds is a least-squares result, not an IMM result:** textbook RLS beats a fairly trained linear-attention Transformer by 0.12 on these walks.

## 2. Transformer ICL fairness

**Was invalid (review §2.2).** IMM-49's ComposeTF was trained for 10 supervised epochs, then 8 ICL steps on the 4 fixed train-walk maps, and scored 0.0. It stayed at 0.0 after 4,000 fresh-task steps, while T steps of in-context gradient descent reached 0.719.

**Fix.** Peers are meta-trained on fresh tasks: a new \(W = 0.75Q + 0.25I\) per episode, with rows drawn from train walks only.
- **`lsa3_fresh` (primary).** Three linear self-attention layers on `[x; y]` tokens, 98,304 parameters (ComposeTF has 95,936), 20,000 steps.
- **`composetf_fresh`.** IMM-49's ComposeTF on its interleaved tokens, 12,000 steps.
- **`softmax_deep_fresh`.** A softmax Transformer on `[x; y]` tokens: d = 128, 4 layers, 830,336 parameters, 4,000 steps. It is budget-limited on CPU.
- **`lsa3_fixed4` (control).** The primary architecture trained on the 4 fixed maps, the IMM-49 task distribution.
- **References.** T steps of in-context GD from W = 0, for T ∈ {1, 8, 64, 1024}. These are constructions, not peers.

The best fair peer is picked on validation episodes.

| Honest held episodes (1,024 queries) | Kind | Validation acc@0.8 | Honest acc@0.8 | Honest addr_acc |
|---|---|---|---|---|
| `lsa3_fresh` (primary; best fair peer) | peer | 0.647 | **0.572** [0.542, 0.602] | 0.102 [0.085, 0.122] |
| `composetf_fresh` | peer | 0.000 | 0.000 [0.000, 0.004] | 0.023 [0.016, 0.035] |
| `softmax_deep_fresh` | peer | 0.000 | 0.000 [0.000, 0.004] | 0.004 [0.002, 0.010] |
| `lsa3_fixed4` (IMM-49 task distribution) | control | 0.000 | 0.000 [0.000, 0.004] | 0.004 [0.002, 0.010] |
| `composetf_published` (IMM-49 recipe) | reproduction | 0.000 | 0.000 [0.000, 0.004] | 0.002 [0.001, 0.007] |
| In-context GD, T = 1 | construction | | 0.224 [0.199, 0.250] | 0.068 [0.054, 0.085] |
| In-context GD, T = 8 | construction | | 0.566 [0.536, 0.596] | 0.155 [0.134, 0.179] |
| In-context GD, T = 64 | construction | | 0.634 [0.604, 0.663] | 0.263 [0.237, 0.291] |
| In-context GD, T = 1024 | construction | | 0.677 [0.647, 0.705] | 0.292 [0.265, 0.321] |

- **IMM-49's recipe reproduces its zero.** It scores 0.000 on seeds 0–1.
- **The primary peer is at least one GD step.** It beats T = 1 by +0.349 (359 against 2; blind +0.346) and ties T = 8 (12 against 6, p = 0.24). It trails T = 64 (0 against 63) and T = 1024 (0 against 107).
- **IMM-49's zero came from its training tasks.** The same LSA trained on the 4 fixed train-walk maps memorises them, reaching training loss about 0.05 (1 − cos), and scores 0.000 on held walks. Trained on fresh maps it reaches about 0.15 and scores 0.572.
- **The softmax peers are budget-limited.** Both stay at 0.000. ComposeTF's training loss stalls at 0.68–0.72. The deep peer ends at 0.68–0.79 and was still falling at its 4,000-step cap on three of four seeds. This run says nothing about softmax Transformers trained at scale.
- **The peer reads the demos and never saw held data.** Noise or wrong-walk demos send it to 0.000. No peer trained on a held row: the 5,014–5,071 training rows touched per seed include none. LSA has 98,304 parameters against ComposeTF's 95,936 (2.5% apart).

**Verdict.** TF-SCORES-ZERO is **FALSIFIED**. A param-matched linear-attention Transformer meta-trained on fresh tasks scores 0.572 on the honest episodes (blind 0.555), between 8 and 64 steps of in-context GD. The Transformer that scored 0.0 had been trained on four tasks.

## 3. Fused layer: one rule, and P is used

**Was invalid (review §2.3).** The IMM-51 "fused SM-RLS + seq-Delta layer" was `if beta is None: RLS else: DeltaNet`. P was carried along on the coding path but never read, so a NaN-poisoned P left coding bit-identical. The polarity column was left out, and its value was round-off noise broken by `y >= 0`.

**Fix.** One branch-free rule, normalized RLS (NRLS), serves both tasks:

\[ k \leftarrow k/\lVert k\rVert,\quad g = \frac{Pk}{k^\top P k},\quad S \leftarrow S + \beta (v - Sk)\, g^\top,\quad P \leftarrow P - \frac{Pk\,k^\top P}{1 + k^\top P k},\quad P_0 = I/\lambda. \]

With \(P\) frozen at \(I/\lambda\) the same function is exactly DeltaNet; that is the ablation. Polarity is decoded strictly: the sign of the polarity slot, with an abstain (scored wrong) when its magnitude is below \(10^{-3}\).

| Coding, β02 regime (96 sequences) | Nest | State | Bracket | Polarity (strict) |
|---|---|---|---|---|
| NRLS | **1.000** | **1.000** | **1.000** | **1.000** |
| P frozen (= DeltaNet) | 0.963 | 0.915 | 0.948 | 1.000 |
| NRLS, NaN-poisoned P | 0.068 | 0.058 | 0.319 | 0.000 |
| Published fused, NaN-poisoned P (β01) | 0.963 | 0.915 | 0.948 | unchanged |
| NRLS, sign flips at β = 1.25 / 1.5 / 1.75 / 2.0 | 1.000 | 1.000 | 1.000 | 1.000 |

- **P serves coding.** NRLS minus P-frozen on state tracking is **+0.085** (paired p = 4.0e-14); on the blind seeds it is +0.076 (p = 5.4e-7). Poisoning P now collapses coding.
- **The β01 polarity column is an erase.** After a β = 0.85 overwrite the polarity slot reads zero, and the strict decoder abstains for every arm (0.000). A `y >= 0` decoder would report 0.708 for NRLS, 0.625 for P-frozen and 0.042 for the published layer. All three are tie-breaking.
- **half_icl, honest held episodes (1,024 queries).** NRLS scores **0.695** [0.666, 0.723] acc@0.8 against ridge's 0.678 [0.648, 0.706]: within 0.03, and better on 18 discordant queries against 0 (p = 7.6e-6). P-frozen scores 0.502.
- **The writes are not contractive.** NRLS coding writes have \(\lVert I - \beta k g^\top\rVert_2\) up to **4.09**, median 1.05, and 98% exceed 1.

**Verdict.** FUSED-PEERS-RIDGE, FUSED-CODING and FUSED-P-SERVES-CODING **SURVIVE**. One update rule serves both tasks, and P carries the coding gain. The rule is textbook normalized RLS, so the result belongs to RLS, not to an IMM component.

## 4. Spectral: the Householder path

**Was invalid (review §2.4).** "\(\lVert I-\beta kk^\top\rVert\le 1\) ⇒ stable unseen rollout ⇒ CES optional." The "stable" arm was adaptive SM-RLS (β = None), which never forms \(I-\beta kk^\top\). In-bound Householder writes failed the authors' own gates.

**Fix.** The stable arm is an explicit Householder write \(S \leftarrow S(I-\beta kk^\top) + \beta v k^\top\) with unit keys, unit queries and β = 1. Every write is logged: key norm, operator norm, and whether it has Householder form. Two harder conditions were added. Parity gait (even cabinet +1, odd cabinet +2) is not linear on the lattice: its least-squares relative residual is 0.146, against 2.5e-15 for hypernym. The second condition re-draws the demos for each query from cabinets outside the query's 5-cabinet chain.

| t4 exact address (512 queries) | A: linear law | B: parity | C: linear, chain withheld | D: parity, chain withheld |
|---|---|---|---|---|
| **Householder β = 1 (stable arm)** | **0.977** [0.959, 0.987] | 0.115 [0.090, 0.146] | 0.000 | 0.000 |
| Householder β = 0.5 | 0.678 | 0.006 | 0.000 | 0.000 |
| Householder β = 1.5 | 0.779 | 0.068 | 0.000 | 0.000 |
| Householder β = 2 (in bound) | 0.016 | 0.002 | 0.000 | 0.000 |
| Unit keys, β = 3 (out of bound) | 0.000 | 0.000 | 0.000 | 0.000 |
| Non-unit keys, β = 1 | 0.002 | 0.000 | 0.000 | 0.000 |
| SM-RLS (published "stable" arm) | 1.000 | 0.014 | 0.000 | 0.000 |
| Batch ridge | 1.000 | 0.014 | 0.000 | 0.000 |
| NRLS β = 1 | 1.000 | 0.098 | 0.000 | 0.000 |

- The stable arm's logged writes all have unit keys (deviation ≤ 7e-13), operator norm 1.000000 and Householder form. β = 3 writes have norm 2.0.
- **The bound is neither sufficient nor necessary.** β = 2 is in bound and scores 0.016. NRLS writes reach operator norm 11.09 and roll out at 1.000.
- **Least squares beats the stable arm on A.** Ridge is right on 12 queries where Householder is wrong, and never the reverse (p = 4.9e-4).
- **The published rollout was lookup.** In the published setting the demos covered 100% of every query's chain. Withholding the chain sends every arm to 0.000.
- On parity, Householder β = 1 beats ridge (59 against 7 discordant, p = 2.4e-11), but both are far below the 0.75 gate.

**Verdict.** SPECTRAL-HOUSEHOLDER-STABLE **SURVIVES** on the linear covered law (path cosine 0.904; margins over β = 3 and non-unit keys ≥ 0.79). SPECTRAL-BOUND-SUFFICIENT, SPECTRAL-NONLINEAR-LAW and SPECTRAL-UNCOVERED are **FALSIFIED**. Stable rollouts come from exact least squares on a linear law whose transitions are in the demos, not from the spectral bound. CES is not made optional.

## 5. CES: law-id fairness

**Was invalid (review §2.5).** The point baselines did not get the law-id the candidate got. A plain MSE point MLP with the law-id, snapped between steps, scores 1.00 / 1.00. The oracle hard-law rebuild sat in the baseline list. The committed `make_law_batch` crashes.

**Fix.**
- Every learned arm gets the law-id. This is checked structurally, from the model's `forward` signature, and behaviourally with a wrong-law-id control.
- Starts come from held slots (14, 15) and held cabinets (24–31).
- The best point baseline is picked on separate validation starts.
- The oracle is no longer a baseline.
- Every arm uses the same parameter-free readout.
- Each recipe ingredient is ablated.

| Arm (all with law-id) | t1, in-dist | t4, in-dist (7,680) | t4, held slots (960) | t4, held cabinets (2,560) |
|---|---|---|---|---|
| CES candidate (published recipe) | 0.868 | 0.797 [0.788, 0.806] | 0.814 | 0.000 |
| **Point MSE, snap (best on validation)** | 0.999 | **0.996** [0.995, 0.997] | **0.976** | 0.000 |
| Point MSE, free | 0.999 | 0.826 | 0.764 | 0.000 |
| Candidate without basin noise | 0.870 | 0.904 | 0.880 | 0.000 |
| Candidate with MSE instead of energy score | 0.974 | 0.889 | 0.850 | 0.000 |
| Candidate trained at T = 1 | 0.999 | 0.712 | 0.708 | 0.000 |
| Point MSE on the candidate's own transitions, free | 1.000 | 1.000 | 1.000 | 0.000 |

- **The candidate loses to the law-id point baseline.** It wins 24 items and loses 1,556 (p ≈ 0). On the blind seeds the margin is −0.200.
- **Snapping is not what beats it.** Against the pre-registered free point arm, the candidate loses pooled (−0.029, p = 7.6e-7) and ties on the blind seeds (508 vs 509 discordant). A free point MLP trained with MSE on the candidate's own transitions never loses an item to the candidate and wins 1,560.
- **No recipe ingredient helps.** Removing basin noise raises t4 to 0.904. Replacing the energy score with MSE raises it to 0.889. Plain MSE on the same transitions reaches 1.000.
- **All arms use the law-id.** With a wrong law-id every arm drops to ≤ 0.074 at t1.
- **The held-slot pass is not held out.** No training sequence starts on slot 14 or 15, but every such start appears as a gold state inside the candidate's BPTT training sequences. Held cabinets, which never appear, score 0.000 for every arm.
- **IMM-44's published number does not reproduce from its commit.** `make_law_batch` crashes at commit `5260b0b`. With only the loop fixed, the candidate scores t4 0.714 / 0.862 on seeds 0 / 1, against the published 0.932 / 0.810. The result is the same at 1, 2 and 4 threads.

**Verdict.** CES-RECIPE-ATTRIBUTION and CES-REPLACES-HARD-LAW are **FALSIFIED**. The ES + basin noise + BPTT recipe is 20 points worse than a law-id point MLP that snaps. Free emit does not stand in for hard law + rebuild on cabinets it has not seen.

## 6. Gorilla: full-address scorer and live anneal

**Was invalid (review §2.6).** The scorer put the gold cabinet into the scored address, so gorilla scored 1.0 even with zeroed, random or copied μ. Anneal arm 4's σ got no task gradient.

**Fix.**
- The scorer reads the cabinet from the predicted μ block, as the nearest μ over all 40 cabinets, then reads the slot on that cabinet's ring.
- Two new regressors see the full x: an MLP, and a residual MLP whose last layer is zero-initialised.
- Every regressor is tested with μ overridden and with novel σ on the held cabinets.
- The anneal builds its inputs from σ_p and μ + prior_μ inside the loop, and logs the task-gradient norms.

| Held cabinets × 16 slots (512) | Held, full address | μ zeroed / random / copied | Novel σ | 60 epochs |
|---|---|---|---|---|
| SlotReg σ-only (published) | 1.000 [0.993, 1.000] | 0.043 / 0.031 / 0.000 | 0.225 | 1.000 |
| Full-x MLP | 0.000 | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 |
| Full-x residual (primary) | **0.998** [0.989, 1.000] | 0.000 / 0.002 / 0.000 | 0.234 | 0.039 |
| Full-x residual after live anneal | 0.998 [0.989, 1.000] | | | |

- **The scorer now depends on μ.** The worst μ override on any seed scores 0.063.
- **The anneal is wired but does nothing measurable.** The task gradient reaches σ_p (≥ 1.3e-5) and prior_μ (≥ 3.2e-5). But σ moves at most **4.7e-4** on the worst seed, under the pre-registered 1e-3, and the held score is 0.998 before and after.
- **SlotReg's transfer is built in.** It carries the input μ unchanged, so the predicted cabinet is the input cabinet. The residual net starts as the identity.
- **Transfer depends on the shared σ ring and early stopping.** Giving held cabinets their own σ directions drops transfer to 0.23. Training the residual for 60 epochs drops it to 0.04. A plain full-x MLP scores 0.000.

**Verdict.** GORILLA-TRANSFER and GORILLA-ANNEAL are **VOID**: fix gate GO-F4 failed, and the threshold was not moved. Their own claim gates would pass (0.998). Even so, they show only that a regressor which carries μ and learns one rotation on a ring shared by every cabinet transfers that rotation. That is not evidence for learned transfer.

## Verification

`verify.py` re-checks the results two ways. Its output is `verify_mechanism_claim_fixes.json`.

**Mutation tests.** Each original defect was re-injected into the fixed pipeline. The gate that guards it must pass on the real results and fail on the mutated ones. All 9 were caught.

| Experiment | Re-injected defect | Gate: real → mutated | Mutated value, pooled / blind |
|---|---|---|---|
| half_icl | Ridge reported as `best_imm` (IMM-49) | HI-F1 pass → fail | 1 / 1 textbook arm labelled IMM |
| half_icl | Demos may share the query's address (IMM-49) | HI-P2 pass → fail | 210 / 114 same-address demos |
| tf_icl | IMM-49 recipe as the primary peer | TF-F1 pass → fail | −0.224 / −0.209 against one GD step |
| fused | `if beta is None: RLS else: DeltaNet` (IMM-51) | FU-F1, FU-F3 pass → fail | 2 branches; NaN P leaves coding unchanged |
| fused | `y >= 0` polarity decode (IMM-51) | FU-F5 pass → fail | 0.708 / 0.729 "polarity" read from an erase |
| spectral | Adaptive SM-RLS as the stable arm (IMM-51) | SP-F3 pass → fail | 132,096 / 66,048 non-Householder writes |
| ces | Point baseline without the law-id (IMM-44) | CE-P1 pass → fail | 4 / 2 arms without the law-id |
| gorilla | Gold cabinet in the scored address | GO-F1 pass → fail | 1.000 / 1.000 under μ override |
| gorilla | σ_p outside the task graph (anneal arm 4) | GO-F2 pass → fail; GO-F4 already failed | Task gradient 0 / 0 |

**Independent rechecks.** Each headline number was recomputed through a different code path:
- **Ridge, blind seeds.** Solved as an augmented least-squares system instead of the normal equations: item agreement 1.000 with the saved results.
- **Best fair Transformer.** Recomputed from per-item results: 0.572, equal to the saved value. McNemar against one GD step via scipy: 359 against 2.
- **Householder operator norms.** The closed form \(\max(1, \lvert 1-\beta\rvert)\) matches every logged write: 1.000 for β ≤ 2, 2.000 for β = 3.
- **CES.** Margin and McNemar via scipy: −0.199, 24 against 1,556, equal to the saved values. The free-rollout comparisons in §5 come from this recheck.
- **Fused.** Paired t-test via scipy: p = 3.99e-14, against the saved 4.00e-14.
- **Gorilla.** Held score by joint nearest neighbour over all 640 full states, instead of μ-then-σ decode: item agreement 1.000 on the blind seeds.
- **Procrustes ill-posedness, which explains HI-P1.** Fit rank is 32 of 64. Across numerically equivalent SVD routes, acc@0.8 spreads by up to 0.047 and addr_acc by up to 0.109. Ridge's spread under the same 1e-12 perturbation is 0.

## Disclosures

- **Amendment before evaluation.** After dev seed 100, two protocol details changed in `9ce5876` (9:10 PM EST), before any evaluation seed ran; no gate or threshold changed.
  - The validation episodes now draw rows from one train walk per episode. The first draft pooled four walks, which spans more dimensions than any held episode.
  - The deep softmax peer's parameter count was corrected to 830,336.
- **HI-P1 stays failed.** The gate covered all four published arms. It was not narrowed to the three well-posed ones after the Procrustes mismatch was found, so HALF-ICL-IMM-BEAT stays VOID.
- **One diagnostic arm was added after pre-registration.** `point_mse_lawid_seqdata_free` (CES) is used by no gate except the all-arm law-id checks, which it can only make harder to pass.
- **The VOID rule was kept.** It voids gorilla on a fix gate whose value (4.7e-4) is about half its threshold (1e-3). The threshold was not moved after the result was seen.
- **Vendored sources.** The unmerged modules these fixes build on (PRs [#32](https://github.com/Mrpoink/Inventive-Machine-Model/pull/32), [#37](https://github.com/Mrpoink/Inventive-Machine-Model/pull/37), [#39](https://github.com/Mrpoink/Inventive-Machine-Model/pull/39)) are copied byte-for-byte in `ed6e5a4`. Their branch, commit and md5 are listed in `python/mechanism_claim_fixes/vendored_sources.json`. The CES module is the loop-fixed copy from PR #37.
- **Compute and reproducibility.** Everything ran on CPU: torch 2.15.0+cpu, numpy 2.5.5, OpenBLAS 0.3.34. The Transformer peers ran with 2 torch threads per seed. Every result JSON was produced by committed code. Per-item arrays are kept in the JSON so that `verify.py` can recompute every McNemar test.

## Reproduce

```bash
cd python/mechanism_claim_fixes
python3 fused_nrls.py && python3 spectral_householder.py && python3 ces_lawid_fair.py && python3 gorilla_full_x.py
python3 tf_icl_peers.py --seeds 0 1 --threads 2 & python3 tf_icl_peers.py --seeds 2 3 --threads 2; wait
python3 tf_icl_peers.py --combine
python3 half_icl_honest.py
python3 verify.py && python3 summarize.py
```

Outputs go to `public/data/mechanism_claim_fixes/`. `summary.json` collects every gate, claim verdict and mutation test.
