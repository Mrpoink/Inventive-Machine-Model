# Verify — Composed stack pipe (IMM-48)

**Verdict: `VERIFIED`.** `hard_fails=[]`.

Recomputed stack / emit / naming gates from `public/data/experiment_composed_stack_pipe.json`; honesty traps OK; fresh seed **7** replicates PASS pattern.

| Check | Result |
|-------|--------|
| public_beat_claim=false | ✓ |
| is_general_model=false | ✓ |
| mode_bits_not_open_k | ✓ |
| stack gates recompute | ✓ |
| free emit PASS / soft FAIL / hard PASS | ✓ |
| naming 1.0/0.0 + coords weak | ✓ |
| composed_pass_vs_prior / vs_best | ✓ |
| fresh seed 7 | ✓ (see RESULTS) |

Artifact: `public/data/verify_composed_stack_pipe.json`.
