# Documentation index — Inventive Machine Model

Start here if you are new to the repo or handing this to another agent.

| Doc | Purpose |
|-----|---------|
| [`../README.md`](../README.md) | Project overview, how to run, current spine |
| [`WORKING_WITH_ME.md`](WORKING_WITH_ME.md) | How to talk to / work with the project owner |
| [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md) | Short checklist for any new agent session |
| [`CURRENT_STATUS.md`](CURRENT_STATUS.md) | Verified state, holes left, next priority |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Compose lattice, motion, emit, stacking |
| [`EXPERIMENT_MAP.md`](EXPERIMENT_MAP.md) | Key experiments → results → verify scripts |
| [`../TRANSFER_TO_GITHUB.md`](../TRANSFER_TO_GITHUB.md) | Move this Origin project to private GitHub |
| [`../AUDIT.md`](../AUDIT.md) | Older validity audit — defer to it on conflicts with early RESULTS_* |

## Design / recipe (keep)

| Doc | Role |
|-----|------|
| [`../DESIGN_CONTROLLED_EMBEDDINGS.md`](../DESIGN_CONTROLLED_EMBEDDINGS.md) | Why not GloVe-as-motion |
| [`../CONTROLLED_EMB_RECIPE.md`](../CONTROLLED_EMB_RECIPE.md) | Controlled embedding recipe |
| [`../GEOMETRY_TOKENIZER.md`](../GEOMETRY_TOKENIZER.md) | GeometryTokenizer contract |
| [`../ENGLISH_EMB_UNDER_SYNTHETIC.md`](../ENGLISH_EMB_UNDER_SYNTHETIC.md) | English wears synthetic law |
| [`../MOTION_EMIT_HARD_EXAMPLE.md`](../MOTION_EMIT_HARD_EXAMPLE.md) | Whiteboard tensor walkthrough |
| [`../DECODER_PROBLEM_REFRAME.md`](../DECODER_PROBLEM_REFRAME.md) | What the decoder must do |

## Recent verified result writeups

| Doc | Verdict |
|-----|---------|
| [`../RESULTS_GENERAL_MODEL_PUSH.md`](../RESULTS_GENERAL_MODEL_PUSH.md) | `GENERAL_PUSH_VERIFIED` — 2 PASS / 2 PARTIAL |
| [`../RESULTS_SEMANTICS_PATH_AB.md`](../RESULTS_SEMANTICS_PATH_AB.md) | `PATH_AB_VERIFIED` |
| [`../RESULTS_PMI_CABINET_ASSIGN.md`](../RESULTS_PMI_CABINET_ASSIGN.md) | `PMI_ASSIGN_VERIFIED` |
| [`../RESULTS_EMIT_GAP_FIX.md`](../RESULTS_EMIT_GAP_FIX.md) | Mix train closes gold/ŷ gap |
| [`../RESULTS_MOTION_EMIT_TRAIN.md`](../RESULTS_MOTION_EMIT_TRAIN.md) | `MOTION_EMIT_VERIFIED` |
| [`../VERIFY_HARSH_FAIRNESS.md`](../VERIFY_HARSH_FAIRNESS.md) | Speed illusion debunked |

Historical `RESULTS_*.md` / `PHASE_*.md` / `VERIFY_*.md` at repo root are retained for the research trail. Prefer **CURRENT_STATUS** + recent RESULTS above when claims conflict with older phases.
