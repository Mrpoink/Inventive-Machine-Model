# Residual and energy bakeoff — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `08403bdc5007fe869b16e29cdb5d7b0881c23ea819f660213dce48e7631bc054`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can a learned head that unrolls a rebuild residual, or a learned head that
descends an anchored energy, recover the law index k from a clean unlabeled
step as well as rebuild-fit s does? Plain cross-entropy on the width-64
sidecar is the learned baseline. s is the ceiling. The query has no mode bit,
no law-name label, and no oracle k. μ and σ stay frozen. k is drawn uniformly
and independently of the address (c, s). Chance is 0.20 over five laws.

The attempts are not a wider MLP and not a new loss on the old MLP. Each
attempt has five scalar parameters, initialized at the zero vector, and a
fixed computation graph. The fit salts reserved for the attempts do not enter
the update. Training does not add noise to the frames.

A head that calls hard decode, or that returns the rebuild-fit scorer under
another name, is not an attempt. The frozen two-frame residual is scored so
the comparison is visible. It is not eligible. The same picks as s are not a
new win. A gain that exists only on the mirror/stay tie is not a new win.
Above-chance accuracy is not a pass.

On this sidecar the published counts, locked before this file, are plain CE
2432/4096 and the one-frame CE 802/4096. Rebuild-fit s is 4003/4096 with 186
mirror/stay collisions, and 994/1024 on fresh seed 7. A rerun that misses any
of those integers voids the campaign. The gate does not refit the recipe.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Within-isometry accuracy has to clear 0.60, and its
shuffle and noise have to fall to 0.40 or below.

## Architectures

The before frame is split into the cabinet block and the slot block. A soft
code is the softmax of minus beta times the squared distance to each frozen
atom. Beta is exp of a clipped scalar. The clip is 8, so beta stays in
[exp(-8), exp(8)].

`unrolled_residual`. Three iterations. Each iteration adds alpha times the
correlation of the reconstruction residual with the bank. Alpha is clipped to
[-4, 4]. The three alphas start at 0, so the first forward is one soft code
and no residual update. After the third iteration, each law is a fixed
permutation of that code: plus1 rolls the slot by 1, plus3 rolls by 3, mirror
sends slot s to -s, stay leaves the code, and hypernym rolls the cabinet by 1.
The energy is the squared distance from the rebuilt frame to the after frame.
The logit is minus scale times that energy. Scale is exp of a clipped scalar.
The loss is mean cross-entropy to k. The test score is the temperature-1
softmax. Probability floor 0.50.

`energy_hopfield`. The same soft code is the start for every law. Each law
then takes three gradient steps on its own energy. The energy is the squared
rebuild error of that law plus an anchor of coefficient 1 on the squared
distance from the code's reconstruction to the before frame. The gradient of
a squared Euclidean term includes the factor 2. Each coordinate of the update
is clipped to [-5, 5]. Step sizes are exp of clipped scalars and start at 1.
The reported energy, after the three steps, is the rebuild error without the
anchor. Logits, loss, test softmax, and the probability floor match the
unrolled head. The outer gradient is a central difference with step 1e-4.

`unrolled_distill`. The unrolled residual graph, with a different Adam state.
The loss is the unweighted sum of mean cross-entropy to k and mean
cross-entropy to soft-s. Soft-s is rebuild-fit on the clean two-frame training
pair, renormalized to sum to 1. There is no label smoothing. The test score
stays the temperature-1 softmax. The teacher is not a channel on the test query.

The ceiling `law_scorer` is s on the three-frame orbit. That is a different
readout from the two-frame teacher. Both stay frozen.

Plain CE is the published width-64 ReLU sidecar on concat(before, after):
full-batch Adam, learning rate 0.01, 300 epochs, L2 1e-4, init scale 0.02,
init salt 41, fit salt 1. The one-frame ablation uses fit salt 3. The attempts
use Adam at learning rate 0.05 for 300 epochs and L2 1e-4, from the zero
vector. There is no learned temperature at test and no feature standardization.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up. Learned
heads and the CE sidecar use the temperature-1 probability, floor 0.50.
Rebuild-fit s uses its own score, floor 0.50. If the margin is below the
floor, the arm is FALSIFIED even when accuracy is above chance.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k, except that a
survivor which does not beat rebuild-fit does not outrank `law_scorer` when
the scorer also survives. An arm whose prediction hash equals `law_scorer` on
every scored seed, including fresh seed 7, cannot outrank it. Ties follow
`winner_order`, which lists the rebuild scorer first.

A new win over rebuild-fit requires all of the following. The arm's role is
`attempt`. It SURVIVES. Its picks differ from the scorer. Its k is strictly
higher than the scorer on pooled, blind, and fresh. On the rows where the
scorer's score is not tied, its accuracy is strictly higher than the scorer
on those same three splits.

An attempt beats plain CE when it SURVIVES, plain CE SURVIVES, its picks
differ from `plain_ce`, and its k is strictly higher on pooled, blind, and
fresh. Beating plain CE does not by itself beat s.

The gap is closed when an attempt SURVIVES, beats plain CE, and either its
picks match s on every scored seed or its k is at least the scorer's k minus
0.01 on pooled, blind, and fresh. Closing the gap is the architectural claim.
It is not a new win when the picks match s.

If every eligible arm survives, the campaign is PASS. If some survive and
some do not, the campaign is PARTIAL. If none survive, the winner is NONE and
the campaign is FAIL. The single-frame arm is eligible and is expected to
miss, so a step-specific result is PARTIAL. NONE is not a general model.
PARTIAL is not a query-only recovery. A head that matches s is not a new
mechanism beyond baking the residual into the architecture.

## Eligible

unrolled_residual, energy_hopfield, unrolled_distill, plain_ce, no_step_ce,
law_scorer.

## Not eligible

frozen_residual, constant_prior, mode_bits, oracle_rebuild, one_demo.
Mode bits and oracle k contain the law index. They cannot win. They are
scored so a leak is visible. The frozen residual is the hard two-frame
distance. It cannot win.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. The fitted head stays as it was. Trap noise adds N(0, 1) to every
test frame, then rescores. Zero replaces the frames with zeros, then
rescores. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- a sidecar input width is not the unlabeled geometry width
- an attempt does not read two frames, or it is marked as calling hard decode
- an attempt parameter count is not 5
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode channel kept under geometry noise < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- the no-step arm has test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- law_scorer on seeds 0–3 is not 4003/4096 correct, or its mirror/stay collisions are not 186
- law_scorer on fresh seed 7 is not 994/1024 correct
- plain CE on seeds 0–3 is not 2432/4096, or the one-frame CE is not 802/4096
- train input noise is turned on, or an eligible observation names noise or a mode bit
- the unroll is not 3 steps, the energy descent is not 3 steps, the anchor is not 1, the attempt learning rate is not 0.05, or the clips are not 8, 4, and 5
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation
- mode bits are marked eligible
- frozen residual is marked eligible
