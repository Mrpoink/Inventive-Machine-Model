# Query-cue distill — verdict

**FAIL.** Held-out query-only accuracy sits at chance. Pre-registered gate: `docs/query-cue-distill-preregister.md` (gate_hash `4568cb4e…2d532`, matches the committed `gate.json`). Numbers: `docs/query-cue-distill-numbers.json`. Code: new package `python/imm_query_cue_distill/` on branch `cursor/query-cue-distill-716d`. No VOID condition tripped, so the FAIL is a real read, not a broken harness.

## Short version, soft talk

We let a teacher look at train (x, after) pairs, score each of the five law rebuilds, and turn those scores into soft labels. A small head learned to match them from x alone. Then we took the after away and asked it to name the law on eight cabinets it had never seen. It guessed at chance: 1008 right out of 5120, 19.7%, where chance is 20%. I don't think that's a tuning problem. In this world, x just doesn't say which law was used, and no amount of squeezing the teacher's opinion into the head can add that back.

## Gate numbers

| Check | Result | Needed |
|---|---|---|
| Pooled held-out accuracy (seeds 0,1,2,3,7; N=5120) | **0.1969** (1008/5120) | ≥ 0.23 |
| One-sided exact binomial p vs 0.20 | **0.717** | < 0.001 |
| Seeds above chance | 3 of 5 (0.203, 0.205, 0.186, 0.204, 0.187) | ≥ 4 |

All three gate checks fail. The per-seed spread (0.186–0.205) is what a fair 0.2 coin does at N=1024 per seed (sd about 0.0125).

## Controls (all behaved)

| Control | Result | Reading |
|---|---|---|
| hard_ce_head (gold labels, same MLP) | 0.2021 pooled mean | soft labels aren't worse or better; both chance |
| shuffled_target_head | 0.1994 | chance, as it must be; does not clear the gate |
| constant_prior | 0.2061 | chance |
| coupled_world (k = fixed function of slot) | **0.964** mean held-out | pipeline works when the information exists, so the harness is fine |
| teacher_oracle (sees the after, not an arm) | 0.974 | k is readable from the after; the 2.6% miss is the mirror/identity tie at slots 0 and 8 |
| y_invariance | max logit diff 0.0 | head provably ignores y at test |
| MI leak check, I(k; address) − shuffled | mean gap +0.003 bits (per seed −0.011…+0.019), well under the 0.10 bound used earlier | sampler isn't leaking k into the address |

## Extra things I noticed

- Teacher soft targets are really soft: mean entropy 0.358 nats on train pairs, but argmax still equals gold off the tie slots, which is why the oracle is 0.974.
- On held-out queries the head is a little **worse than a uniform guess** against the teacher's soft scores (KL 1.345 vs 1.251). It spends capacity memorising which train address saw which law, and that carries nothing to new cabinets. Accuracy on seen-address new reps is also ~0.20 (0.1995), so even memorised addresses don't help when k is redrawn each time.
- Soft vs hard labels made no difference. Distillation is not the missing ingredient.

## What this does and doesn't say

- It **does** say: distilling a rebuild-residual teacher into a query-only head does not buy open-k when k is independent of the address. The soft labels are a more informative view of the *after*, not of the *query*.
- It does **not** say query-only k is impossible in every world. The coupled-world control shows that when x carries the cue, the same head finds it (0.96). The open question is whether a real task's queries carry such a cue; here, by the convention carried over from earlier query-k work, they don't.
- So this is a FAIL for the arm, but also close to a tautology of the setup. I flagged that expectation in the pre-registration before running. If the next try should have a chance, it needs a world where query features and k are actually coupled, or a test-time observation beyond x (which this arm was told not to have).

## Not done / caveats

- Single-architecture head (2×128 MLP), single temperature (0.5), one noise level (0.03). I didn't sweep them; the gate was fixed in advance and the null is structural, so I don't expect sweeps to move it.
- Fresh world, so numbers aren't directly comparable to the earlier query-k tables even though the convention (uniform k, independent of address, five laws, 16 slots) matches.
- Debug seed 100 was used once to make the code run (0.200). Excluded from the pooled numbers.
