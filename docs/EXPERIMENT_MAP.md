# Experiment map (high-signal)

Run from `python/` unless noted. Prefer `verify_*.py` before citing numbers.

## Core geometry & walks

| Experiment | Verify / results | What it established |
|------------|------------------|---------------------|
| `experiment_open_english_walks_compare.py` | `VERIFY_OPEN_ENGLISH_WALKS.md` | Open-English assignment + walks; ICL vs half-held |
| `experiment_fair_tf_benchmark.py` | `VERIFY_FAIR_TF_BENCHMARK.md` | Param-matched vs ComposeTF |
| `verify_harsh_fairness.py` | `VERIFY_HARSH_FAIRNESS.md` | Debunked speed illusion |
| `experiment_public_fewshot_classify.py` | `VERIFY_PUBLIC_FEWSHOT_CLASSIFY.md` | SST-2 / AG News compose→clf |

## Decoder / emit

| Experiment | Verify / results | What it established |
|------------|------------------|---------------------|
| `experiment_decoder_layers_suite.py` | `VERIFY_DECODER_LAYERS_SUITE.md` | Layer options for emit |
| `experiment_motion_emit_train.py` | `RESULTS_MOTION_EMIT_TRAIN.md` | Motion-then-emit; ablations |
| `experiment_emit_gap_fix.py` | `RESULTS_EMIT_GAP_FIX.md` | Mix gold+\(\hat y\) closes gap |
| Hard example | `MOTION_EMIT_HARD_EXAMPLE.md` | Whiteboard tensors |

## Semantics / labeling

| Experiment | Verify / results | What it established |
|------------|------------------|---------------------|
| `experiment_pmi_cabinet_assign.py` | `RESULTS_PMI_CABINET_ASSIGN.md` | 1st-order PMI fail; 2nd-order weak pass |
| `experiment_semantics_path_ab.py` | `RESULTS_SEMANTICS_PATH_AB.md` | WN+PMI hybrid; Path B bootstrap stacks |
| `experiment_fill_holes_reframe_rerun.py` | `VERIFY_FILL_HOLES_REFRAME_RERUN.md` | Related-pair meter; constrained emit |

## General-model push

| Experiment | Verify / results | What it established |
|------------|------------------|---------------------|
| `experiment_general_model_push.py` | `RESULTS_GENERAL_MODEL_PUSH.md` / `verify_general_model_push.py` | Gaps 1–4 PASS/PARTIAL + holes left |
| `experiment_slot_spine.py` | `RESULTS_SLOT_SPINE.md` / `verify_slot_spine.py` | Rebuild \(x'=\mu_c+\sigma_{s'}\). `SLOT_SPINE_PARTIAL`. Not a rescore of the published English numbers |
| `experiment_amend_suite.py` | `RESULTS_AMEND_SUITE.md` / `verify_amend_suite.py` | Six ideas, then combinations. `AMEND_SUITE_VERIFIED`. Readout is required. Not a rescore of the published English numbers |
| `python -m imm_query_cue_decompose.run` | `RESULTS_QUERY_CUE_DECOMPOSE.md` / `python -m imm_query_cue_decompose.verify` | Query-only k from law-axis and cabinet-neighbor features. Canonical FAIL, winner NONE. Neighbor features reach the Bayes ceiling only in a world where k really depends on x. Not a general model |

## Data deps (local)

| Path | Use |
|------|-----|
| `data/wikitext-2-raw/` | PMI / co-occur |
| `data/glove/glove.6B.50d.txt` | Labeler contrast only (not \(x\)) |
| `/tmp/words_alpha.txt` or `words_20k` | Lexicon surfaces |
| HF `fancyzhx/ag_news`, `stanfordnlp/sst2` | Public probes |

## JSON artifacts

Machine outputs live under `public/data/experiment_*.json` and `public/data/verify_*.json`.
