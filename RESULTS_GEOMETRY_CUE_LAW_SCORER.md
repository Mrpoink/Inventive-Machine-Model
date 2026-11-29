# Geometry cue + law scorer

Overall: `PARTIAL`. Winner: **law_scorer**. Query-only open-k: **FAIL**. Not a general model.

Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. Eligible arms see geometry only. Mode bits, a named demo, and oracle k cannot win.

Gate hash `13ebd2018c835f105e3593a2d4c3de8c2b593f8e0f6753991312092312164f01`. MI gap on seeds 0–3: 0.000 bits.

s(law | frames) is the fraction of decoded steps that law rebuilds. The graphed argmax is the `law_scorer` row. A single frame has no step, so that surface is 0.

| Arm | Role | Verdict | Reason | Pooled k | Margin | Within iso | Iso shuffle |
|---|---|---|---|---:|---:|---:|---:|
| multi_view_orbit | eligible | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 0.198 |
| law_prototypes_softmax | eligible | FALSIFIED | flat_margin | 0.201 | 0.022 | 0.254 | 0.245 |
| law_prototypes_argmax | eligible | FALSIFIED | flat_margin | 0.602 | 0.022 | 1.000 | 0.334 |
| unlabeled_traj_stubs | eligible | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 0.343 |
| invariant_features | eligible | SURVIVE | pass | 0.977 | 0.936 | 0.962 | 0.224 |
| law_scorer | eligible | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 0.198 |
| point_invariant | control | CONTROL | not_eligible | 0.202 | 0.014 | 0.138 | 0.141 |
| public_multiview | control | CONTROL | not_eligible | 0.189 | 0.438 | 0.314 | 0.316 |
| constant_prior | control | CONTROL | not_eligible | 0.211 | 0.000 | 0.351 | 0.351 |
| mode_bits | control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 0.191 |
| oracle_rebuild | control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 |
| one_demo | control | CONTROL | not_eligible | 0.977 | 0.947 | 1.000 | 0.350 |

On every scored seed the three-frame scorer, the multi-view arm, and the one-step stub make the same picks. That pick is the unlabeled address step. The prior repair measured the same step at 0.977 and did not count it as query-only. A third frame does not add a new decision for these five laws.

Prototype softmax and argmax share one score array. A margin under 0.50 falsifies both, including when the argmax ranking is above chance. Stay sits on the zero displacement, which is also a mirror exemplar, and a held-out hypernym chord is farther from the hypernym bank than from that zero.

Figures: `public/data/geometry_cue_media/geometry-cue-law-score-matrix.png`, `public/data/geometry_cue_media/geometry-cue-law-score-vs-slot.png`, `public/data/geometry_cue_media/geometry-cue-prototype-score-matrix.png`.

This does not close query-only open-k. The point-invariant control is the prior failure mode. The public slot camera does not use the hidden law and stays at chance.
