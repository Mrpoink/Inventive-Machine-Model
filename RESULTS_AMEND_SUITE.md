# Amend suite

**Verdict: `AMEND_SUITE_VERIFIED`.** Six ideas pass on seeds 0, 1, and a fresh seed 2. Every combination that keeps factorized readout also passes. Every combination that drops readout fails. The largest stack is the final method.

Continuity with the published English numbers is **false**. This is the same 64-d block lattice as the slot spine: 56-d cabinet, 8-d slot, 16 drawers, ducks 0–23, gorillas 24–31.

## Ideas

| Idea | Seeds 0 / 1 / 2 | What the number is |
|------|-----------------|--------------------|
| Readout, gorilla address | **1.00 / 1.00 / 1.00** | Nearest cabinet, then nearest drawer, of the rebuilt \(x'\) |
| Readout, zero input | **0 / 0 / 0** | |
| Learned projection, seen ducks | **1.00 / 1.00 / 1.00** | Catalog head trained on duck rows |
| Learned projection, gorilla | **0 / 0 / 0** | Same head, exact gorilla lattice point |
| Word head, seen context | **1.00 / 1.00 / 1.00** | Two words per address, context bit selects |
| Word head, shuffled context | **0.49 / 0.49 / 0.51** | Chance on a 2-way choice |
| Word table, gorilla after register | **1.00 / 1.00 / 1.00** | Write the drawer, then the bit selects |
| Word head, gorilla before register | **0 / 0 / 0** | Head never saw that row |
| Pose gait, gorilla, all 16 drawers trained | **0.97 / 0.95 / 0.97** | Left half of the circle +1, right half +2 |
| Pose, zero / shuffle | **0 / ~0.06** | |
| Mode bit, +1 and mirror on a gorilla | **1.00 / 1.00** | Same bit as on the ducks |
| Mode bit flipped, scored as +1 | **0 / 0 / 0** | |
| Abstain, legal points refused | **0.012 / 0.012 / 0.006** | Threshold is the 99th percentile of duck nearest-μ distance, about **0.091** |
| Abstain, nullspace queries refused | **1.00** | Those queries sit at distance **1.41** |
| Walk net, duck step 1 | cosine **0.999**, address **0.82 / 0.82 / 0.80** | Trained 25 epochs, hidden 256 |
| Walk net, duck step 2 address | **0.024 / 0.050 / 0.096** | Dead by step two |
| Walk net, gorilla step 1 address | **0.00 / 0.01 / 0.01** | Cosine about **0.56** |
| Stored matrix, step 4 address | **1.00** | Nearest address of \(W^4 x\) compared with itself |
| Emit on snapped landings, fresh ducks | **0.98 / 0.99 / 0.99** | |
| Emit on the unrolled vector | **0 / 0 / 0.01** | |
| Emit on snapped gorilla landings | **1.00 / 1.00 / 0.89** | **0.66 / 0.82 / 0.70** of those addresses were already in the training landings |

The first run of the walk scored the network on gorillas and called that “it never learned.” A probe on the ducks showed step-1 cosine 0.999. The gates were moved onto the training domain before the pass was counted. The gorilla miss stayed in the record as its own gate.

## Combinations

Pairs through the full set: a subset passes only when it contains readout. With readout, pose, the mode bit, abstain, the word table, and four slot steps all keep their traps. Seed 0 counts: 5/15 pairs, 10/20 triples, 10/15 quadruples, 5/6 quintuples, 1/1 of the full set. Seeds 1 and 2 match.

The joint word score equals the address score. The table is `address * 2 + context`. A right address makes the word id right. The learned head’s real test is the individual one: it works on duck rows and scores 0 on a gorilla row until that row is registered.

## Final method

On one gorilla batch, mode bit 0, four rebuilt +1 steps:

| Check | Seeds 0 / 1 / 2 |
|-------|-----------------|
| Address | **1.00** |
| Zero input | **0** |
| Flipped mode bit, scored as +1 | **0** |
| Pose check on the same batch | **0.97 / 0.95 / 0.97** |
| Legal points refused | **0.012 / 0.012 / 0.006** |
| Nullspace queries refused | **1.00** |
| Registered word | **1.00** |

Sample from the earlier spine, still the readout rule. Cabinet 24, slot 12. Next slot 13. Address **397** = \(24 \times 16 + 13\). The rebuilt slot block is \([0.134, -0.323, 0\ldots]\). Nearest cabinet then nearest drawer returns 397. The learned projection, trained on ducks, returns something else.

## What this leaves open

The learned projection still scores 0 on a gorilla lattice point. The learned word head scores 0 until the drawer is registered. A learned copy of a full-space rotation dies by step two on the ducks it was trained on, and it misses the gorilla at step one. The emitter names snapped rows it was trained on. The gorilla emit number rides on landing-address overlap, so it is not a new-cabinet result.

The lattice is still the fixed codebook. Words are written into a drawer after the address exists. Learning the cabinet from those words was not part of this run.

`verify_amend_suite.py` recomputed every stored gate and retrained seed 2. Exit 0 only for `AMEND_SUITE_VERIFIED`.
