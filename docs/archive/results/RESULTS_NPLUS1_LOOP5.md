# N+1 Loop 5 — Invent reform (transition + unused)

**Verdict: `TRANSITION_PARTIAL_GENERALIZATION + UNUSED_PROPOSAL_NULL`**

Type-holdout invent abandoned (L4). Two new invent defs:

## A) Transition holdout
Withhold 15% of train `(prev_addr → next_addr)` edges. Middle never sees them; eval asks if longer context recovers them.

| | |
|--|--|
| Restricted bigram on held edges | **0.000** (by construction) |
| Full bigram on held edges (upper bound) | **0.168** |
| **Withheld signal room** | **0.168** — teachable! |
| Raw TF middle on held | **0.030** |
| Recovery of full bigram | **~18%** |

So unlike L4 type-holdout, **a pattern exists**. The middle only partially grabs it (beats “no edge” baseline, far below count upper bound).

## B) Unused-address proposals
On top-20% entropy steps, pick highest-logit **unused** catalog address; score recon cos vs gold next compose.

| | |
|--|--|
| Beats random unused | **≈ 0 / slightly negative** |
| Argmax lands on unused | **0.0** |

No invent signal here at this budget.

## Takeaway
- **Transition invent is the viable path** (room ~0.17). Next lever: longer/stronger context middle aimed at recovering withheld edges (close the 0.03 → 0.17 gap).
- **Unused-slot invent is still dead** without a training objective that rewards unused proposals.
