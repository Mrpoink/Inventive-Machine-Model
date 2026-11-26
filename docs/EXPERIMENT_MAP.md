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

## Mechanism-claim fixes (IMM-54 review, Section 8)

| Experiment | Verify / results | What it established |
|------------|------------------|---------------------|
| `mechanism_claim_fixes/half_icl_honest.py` | `RESULTS_MECHANISM_CLAIM_FIXES.md` §1 / `mechanism_claim_fixes/verify.py` | Ridge is textbook, not IMM. HALF-ICL-IMM-BEAT `VOID`: the winner is textbook NRLS and IMM arms score 0 |
| `mechanism_claim_fixes/tf_icl_peers.py` | §2 | Fair TF peer scores 0.572, not 0. TF-SCORES-ZERO `FALSIFIED` |
| `mechanism_claim_fixes/fused_nrls.py` | §3 | One NRLS rule serves half_icl and coding, and P carries the coding gain. `SURVIVES` |
| `mechanism_claim_fixes/spectral_householder.py` | §4 | Householder β = 1 is stable on the linear covered law. The bound is not sufficient, and nonlinear or uncovered rollouts fail. 1 `SURVIVES`, 3 `FALSIFIED` |
| `mechanism_claim_fixes/ces_lawid_fair.py` | §5 | A law-id point MLP beats the CES recipe by 0.20, and held cabinets score 0. `FALSIFIED` |
| `mechanism_claim_fixes/gorilla_full_x.py` | §6 | Full-address scorer reads μ; the wired anneal moves σ < 1e-3. `VOID` |

## Data deps (local)

| Path | Use |
|------|-----|
| `data/wikitext-2-raw/` | PMI / co-occur |
| `data/glove/glove.6B.50d.txt` | Labeler contrast only (not \(x\)) |
| `/tmp/words_alpha.txt` or `words_20k` | Lexicon surfaces |
| HF `fancyzhx/ag_news`, `stanfordnlp/sst2` | Public probes |

## JSON artifacts

Machine outputs live under `public/data/experiment_*.json` and `public/data/verify_*.json`. The mechanism-claim fixes write to `public/data/mechanism_claim_fixes/`, where `summary.json` collects every gate, verdict and mutation test.
