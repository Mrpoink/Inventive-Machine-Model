# Query-only k repair — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `27ed76803e6c36ebb01c529e563ca6a614a2b05e005db5e5cf3d7e3d5254aaff`

## Claim

Recover law index k from one query x, with μ/σ frozen and emit = law then rebuild.
No labeled demos, no unlabeled orbit, no mode bits, no oracle law id.
k is drawn uniformly and independently of the address (c, s). x = [μ_c ; σ_s] exactly.

A query-only arm PASSes only if pooled seeds 0–3, blind seeds 2–3, and fresh seed 7
all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25, wrong-label k≤0.25,
zero/shuffle/noise k≤0.35, and within-isometry accuracy ≥0.60 with its shuffle and noise ≤0.40.
Train-label accuracy must not beat the Bayes address ceiling by more than 0.05.
plus1, plus3, and mirror are one residual class (μ fixed, σ a circle isometry).
Stay is the identity. Hypernym moves μ. Separating only those classes is not an open-k win.
within_iso ≤0.45 means the shared isometries failed the separation gate.
within_iso ≥0.60 with traps collapsed is the only separation PASS.
A class-balanced accuracy ≥0.70 is a separate claim and does not close open-k.
If within_iso >0.45 and the shuffled features stay >0.45, the run is VOID.
Winner is the passing eligible arm with the highest pooled k. If none pass, winner is NONE.
That NONE is a FAIL. It is not a general-model result.

## Eligible (observation = x)

meta_selector, deltanet_fw, energy_consistency, enumerate_snap, bayes_address, invariant_symmetry

## Not eligible

constant_prior (chance), mode_bits and oracle_rebuild (oracle k),
one_demo and meta_support (labeled demo), orbit_delta and deltanet_orbit (unlabeled step).

## Protocol VOID if

- clean decode of x is not exact, or μ/σ hashes change during training
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, mode channel shuffled > 0.35, or geometry-noise+mode < 0.95
- one-demo k < 0.80, or its zero/noise/shuffle traps exceed 0.35
- one-demo mismatch fails to track the demo (≥0.70 demo, ≤0.25 gold)
- orbit-delta k < 0.90, or its shuffle/zero/noise traps exceed 0.35
- constant-prior k > 0.35
- plugin MI gap I(k; address) − I(k_shuf; address) on seeds 0–3 exceeds 0.10 bits
- an eligible arm separates shared isometries (within_iso > 0.45) and the shuffled features still do

## Gate blob

```json
{"arms":{"bayes_address":{"contains_k":false,"context_tokens":1,"eligible":true,"family":"address-conditional mode, the ceiling for any f(x)","input_dim":64,"observation":"x","open_k":true,"query_only":true,"role":"attempt"},"constant_prior":{"contains_k":false,"context_tokens":0,"eligible":false,"family":"always law 0","input_dim":0,"observation":"none","open_k":false,"query_only":true,"role":"chance_control"},"deltanet_fw":{"contains_k":false,"context_tokens":1,"eligible":true,"family":"one-token DeltaNet fast weight, no write sequence","input_dim":64,"observation":"x","open_k":true,"query_only":true,"role":"attempt"},"deltanet_orbit":{"contains_k":false,"context_tokens":4,"eligible":false,"family":"DeltaNet fast weight on a 4-point unlabeled orbit","input_dim":64,"observation":"unlabeled_orbit","open_k":false,"query_only":false,"role":"orbit_control"},"energy_consistency":{"contains_k":false,"context_tokens":1,"eligible":true,"family":"energy over enumerated law rebuilds of x","input_dim":64,"observation":"x","open_k":true,"query_only":true,"role":"attempt"},"enumerate_snap":{"contains_k":false,"context_tokens":1,"eligible":true,"family":"MSE x to y, snap to nearest law rebuild","input_dim":64,"observation":"x","open_k":true,"query_only":true,"role":"attempt"},"invariant_symmetry":{"contains_k":false,"context_tokens":1,"eligible":true,"family":"mu/sigma residuals, fixed sets, and per-law orbit signatures of x","feature_dim":27,"input_dim":64,"iso_laws":[0,1,2],"observation":"x","open_k":true,"query_only":true,"role":"attempt"},"meta_selector":{"contains_k":false,"context_tokens":1,"eligible":true,"family":"prototype selector over the law bank, query x only","input_dim":64,"observation":"x","open_k":true,"query_only":true,"role":"attempt"},"meta_support":{"contains_k":false,"context_tokens":3,"eligible":false,"family":"MLP selector on one labeled demo plus query","input_dim":192,"observation":"one_labeled_demo","open_k":false,"query_only":false,"role":"demo_control"},"mode_bits":{"contains_k":true,"context_tokens":1,"eligible":false,"family":"closed-form argmax of a one-hot law channel","input_dim":69,"observation":"x+mode","open_k":false,"query_only":false,"role":"oracle_control"},"one_demo":{"contains_k":false,"context_tokens":2,"eligible":false,"family":"closed-form law match on one (x, y) demo","input_dim":128,"observation":"one_labeled_demo","open_k":false,"query_only":false,"role":"demo_control"},"oracle_rebuild":{"contains_k":true,"context_tokens":0,"eligible":false,"family":"gold k, then law+rebuild","input_dim":0,"observation":"oracle_k","open_k":false,"query_only":false,"role":"oracle_control"},"orbit_delta":{"contains_k":false,"context_tokens":2,"eligible":false,"family":"closed-form slot/cabinet delta on one unlabeled step","input_dim":128,"observation":"unlabeled_orbit","open_k":false,"query_only":false,"role":"orbit_control"}},"gates":{"attack_salt":11,"batch":256,"blind_seeds":[2,3],"cabinet_law":4,"chance":0.2,"class_balanced_min":0.7,"class_balanced_trap_max":0.45,"constant_prior_k_max":0.35,"d_mu":56,"d_slot":8,"debug_seed_excluded":100,"eligible":["meta_selector","deltanet_fw","energy_consistency","enumerate_snap","bayes_address","invariant_symmetry"],"emit":"law_rebuild","epochs":30,"fresh_seed":7,"hidden":128,"identity_law":3,"invariant_feature_dim":27,"iso_laws":[0,1,2],"k_sampling":"uniform_independent_of_address","lr":0.002,"mi_gap_max":0.1,"mismatch_demo_min":0.7,"mismatch_gold_max":0.25,"mode_bits_k_min":0.95,"mu_sigma":"frozen","n_held_cab":8,"n_laws":5,"n_mi_shuffles":20,"n_slots":16,"n_train_cab":24,"noise_rng_salt":1011,"noise_trap_std":1.0,"one_demo_k_min":0.8,"open_k_min":0.5,"open_t1_min":0.5,"open_t4_min":0.4,"oracle_t1_min":0.9,"oracle_wrong_t1_max":0.25,"orbit_k_min":0.9,"rank":32,"seeds":[0,1,2,3],"slot_scale":0.35,"test_reps":8,"train_ceiling_slack":0.05,"train_reps":6,"trap_k_max":0.35,"weight_decay":0.01,"within_iso_fail_max":0.45,"within_iso_pass_min":0.6,"within_iso_trap_max":0.4,"wrong_label_max":0.25,"wrong_law_t1_max":0.25}}
```
