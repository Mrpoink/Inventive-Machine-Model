# Learned query cue

**FAIL.** Held-out query-only law picks are 507/2560 (0.198). Chance is 0.20. Wilson 95% lower bound 0.183. The writer trains on step-pair labels and on two demo steps. At test it sees only the query. No planted true-k direction.

No-writer and α = 0 are 513/2560, and they match each other prediction for prediction. Shuffled labels are 496/2560. Dropping the mark at test leaves the pooled count at 507/2560. The demo encoder names the training law at about 0.995, and the coupled world (law = slot mod 5) scores 2560/2560, so the trainer can fit a cue when the query contains one.

Gate hash `3f2a3d292edadb5ae6665ee9b9d833b45bdd16d3ef61f41dd6adaaf299efb4d0`. Fit code `608db3d`. Debug seed 100 is excluded. No void line tripped. This is not a general model, and query-only open-k stays closed.

Pre-registration in the repo: `docs/learned_query_cue_preregister.md`. Counts: `public/data/experiment_learned_query_cue.json`.
