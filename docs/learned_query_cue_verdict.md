---
cursor:
  subagentId: "bc-ed386f54-1849-5b1a-a4eb-9fb26557e4d0"
---

# Learned query cue

**FAIL.** Winner: **NONE**. Query-only open-k stays closed. `is_general_model` is false.

The eligible chooser reads a mark that a writer put on the query. Training used the law of each step pair, and two other pairs of that same law, as the signal. At test the writer sees only the query. There is no after-frame, no mode bit, no demo, and no planted true-k direction.

Held-out law picks are 507/2560 (0.198). The Wilson 95% lower bound is 0.183. Chance is 0.20. Every seed is under the 0.30 line. The pooled margin is 0.345, so the chooser is confident on the wrong law. The accuracy lines are the ones that miss.

The training signal was real. On the training rows the demo encoder names the law at 0.994 to 0.997. The writer reaches about 0.49 accuracy on the cabinets it trained on. Those cabinets are orthogonal to the held-out ones, and the fit stays there.

## Held-out accuracy

| Seed | Learned writer | No writer and α = 0 | Labels shuffled | Mark removed at test |
|---|---:|---:|---:|---:|
| 0 | 109/512 (0.213) | 95/512 (0.186) | 100/512 (0.195) | 100/512 (0.195) |
| 1 | 98/512 (0.191) | 93/512 (0.182) | 98/512 (0.191) | 111/512 (0.217) |
| 2 | 98/512 (0.191) | 90/512 (0.176) | 98/512 (0.191) | 110/512 (0.215) |
| 3 | 113/512 (0.221) | 135/512 (0.264) | 100/512 (0.195) | 102/512 (0.199) |
| 7 | 89/512 (0.174) | 100/512 (0.195) | 100/512 (0.195) | 84/512 (0.164) |
| Pooled | 507/2560 (0.198) | 513/2560 (0.200) | 496/2560 (0.194) | 507/2560 (0.198) |

No-writer and α = 0 produce the same predictions on every seed. Removing the mark at test changes which rows are right and leaves the pooled count at 507. The mark is doing something on the training cabinets. It is not carrying the law onto a new cabinet.

Seed 3's no-writer row is the high control, at 135/512. It stays under the 0.32 per-seed void line. The pooled no-writer row is 0.200.

## When the query really has the cue

In the coupled world the law is the slot residue, and the slot is inside the query. The same writer scores 2560/2560. A linear chooser on the raw query also scores 2560/2560, so the slot coordinates already carry that cue. Permuting the training labels brings the writer back to 488/2560 (0.191). The trainer can fit a cue when one is in the query. That world does not decide the canonical verdict.

## Checks

- Demo-encoder training accuracy, canonical writer: 0.995, 0.997, 0.994, 0.997, 0.995.
- Mutual-information gap, largest canonical cell: 0.016 bits. The void line is 0.05.
- Law shares stay inside [0.156, 0.250].
- Constant prior, highest canonical seed: 0.221.
- Pair rebuild error is 0. A second fit of seed 0 hashed to the same weights.
- Eval logits do not move when the same query is scored twice, and a dropped mark matches a chooser that adds nothing.
- No void line tripped.

On the held-out queries the mark is long (mean length about 2.1 to 3.1) and the five law-conditional marks sit close together (mean separation about 0.10 to 0.14). The writer is writing a large mark. The mark does not sort the laws.

## Scope

Winner: `NONE`. `query_only_open_k` is false. `true_k_written_into_query` is false. The planted-direction result is a different campaign. This one asked whether training could learn that direction from demos and step pairs. On held-out cabinets, it could not.

The fit finished 2026-11-30, 2:44pm America/Indianapolis. Gate hash `3f2a3d292edadb5ae6665ee9b9d833b45bdd16d3ef61f41dd6adaaf299efb4d0`. Code `608db3d63c9400653dc53b38618fb17fc3ee6dec`.

Numbers: `/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/learned-query-cue-numbers.json`

Pre-registration: `/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/learned-query-cue-preregister.md`
