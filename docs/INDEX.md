# Documentation Index — Inventive Machine Model

Start here to navigate the experimental ledger, results dataset, verification audits, and historical research archive.

| Doc | Purpose |
|-----|---------|
| [`../README.md`](../README.md) | Project overview, verified headline benchmarks (`v1.11`–`v1.38`), quickstart |
| [`experiment-ledger.md`](experiment-ledger.md) | Full audit ledger across `165` finished campaigns (`v1.11`–`v1.38`, `0` pending) |
| [`../results/README.md`](../results/README.md) | Data dictionary & schema guide for the 5 R-ready CSV tables |
| [`CURRENT_STATUS.md`](CURRENT_STATUS.md) | Early spine milestone state and priorities |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Compose lattice, motion, emit, stacking |
| [`EXPERIMENT_MAP.md`](EXPERIMENT_MAP.md) | Early experiments -> results -> verify scripts |
| [`archive/notes/AUDIT.md`](archive/notes/AUDIT.md) | Early validity audit — defer to it on conflicts with early `RESULTS_*` |

## Verification Reports (`docs/verification/`)

Independent pre-pool, post-pool, contextual `Gate V1`, and clean-room blinded `Gate V2` verification certificates (`VERIFY_*.md`) live in [`verification/`](verification/):
- `v1.21`–`v1.36`: [`VERIFY_V1_21.md`](verification/VERIFY_V1_21.md), [`VERIFY_V1_30.md`](verification/VERIFY_V1_30.md), [`VERIFY_V1_31.md`](verification/VERIFY_V1_31.md), [`VERIFY_V1_32.md`](verification/VERIFY_V1_32.md), [`VERIFY_V1_33.md`](verification/VERIFY_V1_33.md), [`VERIFY_V1_35_STAGE0.md`](verification/VERIFY_V1_35_STAGE0.md), [`VERIFY_V1_36_STAGE0.md`](verification/VERIFY_V1_36_STAGE0.md)
- `v1.37` & `v1.37.1`: [`VERIFY_V1_37_STAGE0.md`](verification/VERIFY_V1_37_STAGE0.md), [`VERIFY_V1_37_1_GATE_V1.md`](verification/VERIFY_V1_37_1_GATE_V1.md), [`VERIFY_V1_37_1_BLINDED_ANGRY.md`](verification/VERIFY_V1_37_1_BLINDED_ANGRY.md)
- `v1.38`: [`VERIFY_V1_38_GATE_V1.md`](verification/VERIFY_V1_38_GATE_V1.md), [`VERIFY_V1_38_BLINDED_ANGRY.md`](verification/VERIFY_V1_38_BLINDED_ANGRY.md), plus JSON certificates [`verify_v1_38_d5_v3_stage_e_v1.json`](../public/data/verify_v1_38_d5_v3_stage_e_v1.json) & [`verify_v1_38_d5_v3_stage_e_v2_blinded.json`](../public/data/verify_v1_38_d5_v3_stage_e_v2_blinded.json)
- Early Fairness Audit: [`VERIFY_HARSH_FAIRNESS.md`](verification/VERIFY_HARSH_FAIRNESS.md)

## Stage Atlases (`v1.31`–`v1.38`)

| Atlas | Stage / Verdict |
|---|---|
| [`v1.31-dualspeed-and-10m-scaling-atlas.md`](v1.31-dualspeed-and-10m-scaling-atlas.md) | `v1.31` Dual-Speed (`L0_fast` + `L1_slow`) vs `IMM-Standard` (`STAGE0_HARD_STOP`) |
| [`v1.32-dualspeed-10m-scaling-atlas.md`](v1.32-dualspeed-10m-scaling-atlas.md) | `v1.32` `L0` Skip-Drop + Unnormalized `aux_mse` (`STAGE0_HARD_STOP`) |
| [`v1.33-around-l1-dualspeed-10m-scaling-atlas.md`](v1.33-around-l1-dualspeed-10m-scaling-atlas.md) | `v1.33` Around-`L1` Dual-Speed `2x2` Matrix Closure (`ARCHITECTURAL_HARD_STOP`) |
| [`v1.35-linear-key-fade-10m-scaling-atlas.md`](v1.35-linear-key-fade-10m-scaling-atlas.md) | `v1.35` Linear Key-Write (`eta_k`) + `L0` `tau=48` Fade (`VERIFIED_CLEAN`, `STAGE0_HARD_STOP`) |
| [`v1.36-dualspeed-2004b-10m-scaling-atlas.md`](v1.36-dualspeed-2004b-10m-scaling-atlas.md) | `v1.36` DualSpeed `L0` VIP + `2,004 B` SPD8 + 4D `v0_seq` (`VERIFIED_CLEAN`, `STAGE0_HARD_STOP`) |
| [`v1.37-fused-4bank-latency-10m-scaling-atlas.md`](v1.37-fused-4bank-latency-10m-scaling-atlas.md) | `v1.37` Fused 4-Bank 5D-Free `2,004 B` CUDA Kernel (`VERIFIED_CLEAN`, `STAGE0_HARD_STOP`) |
| [`v1.37.1-full-10m-campaign-postmortem-atlas.md`](v1.37.1-full-10m-campaign-postmortem-atlas.md) | `v1.37.1` Full `55/55` `N=10` `250k -> 10M` `BABILong` + `Core_88k` (`PARTIAL`; `IMM-Standard 1M` `30.17%` at `32k` > `0p-LastMention`) |
| [`v1.38-prelaunch-tree-and-audit-atlas.md`](v1.38-prelaunch-tree-and-audit-atlas.md) | `v1.38` Pure-IMM Token-LM `P1..P4` Precursor Diagnosis Tree & `Gate V1/V2` Clearance (`APPROVED_CLEAN`) |
| [`V1_38_STAGE_C_AND_D_FINAL_ATLAS.md`](V1_38_STAGE_C_AND_D_FINAL_ATLAS.md) | `v1.38` Stage C (`60/60`, `250k -> 30M`, `0.0` repeats) & Stage D (`10/10` Pretrained Confirmatory `D0..D6`) |
| [`V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md`](V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md) | `v1.38` Stage E (`16,384`-BPE `M_1M` `12/12` 3-arm win & `XL_10M IMM 200M`) & `D5_v3` Fair Code-SFT |

## Design / Recipe Notes (`docs/archive/notes/`)

| Doc | Role |
|-----|------|
| [`DESIGN_CONTROLLED_EMBEDDINGS.md`](archive/notes/DESIGN_CONTROLLED_EMBEDDINGS.md) | Why not GloVe-as-motion |
| [`CONTROLLED_EMB_RECIPE.md`](archive/notes/CONTROLLED_EMB_RECIPE.md) | Controlled embedding recipe |
| [`GEOMETRY_TOKENIZER.md`](archive/notes/GEOMETRY_TOKENIZER.md) | GeometryTokenizer contract |
| [`ENGLISH_EMB_UNDER_SYNTHETIC.md`](archive/notes/ENGLISH_EMB_UNDER_SYNTHETIC.md) | English wears synthetic law |
| [`MOTION_EMIT_HARD_EXAMPLE.md`](archive/notes/MOTION_EMIT_HARD_EXAMPLE.md) | Whiteboard tensor walkthrough |
| [`DECODER_PROBLEM_REFRAME.md`](archive/notes/DECODER_PROBLEM_REFRAME.md) | What the decoder must do |

## Early Verified Result Writeups (`docs/archive/results/`)

| Doc | Verdict |
|-----|---------|
| [`RESULTS_GENERAL_MODEL_PUSH.md`](archive/results/RESULTS_GENERAL_MODEL_PUSH.md) | `GENERAL_PUSH_VERIFIED` — 2 PASS / 2 PARTIAL |
| [`RESULTS_SEMANTICS_PATH_AB.md`](archive/results/RESULTS_SEMANTICS_PATH_AB.md) | `PATH_AB_VERIFIED` |
| [`RESULTS_PMI_CABINET_ASSIGN.md`](archive/results/RESULTS_PMI_CABINET_ASSIGN.md) | `PMI_ASSIGN_VERIFIED` |
| [`RESULTS_EMIT_GAP_FIX.md`](archive/results/RESULTS_EMIT_GAP_FIX.md) | Mix train closes gold/y_hat gap |
| [`RESULTS_MOTION_EMIT_TRAIN.md`](archive/results/RESULTS_MOTION_EMIT_TRAIN.md) | `MOTION_EMIT_VERIFIED` |
| [`VERIFY_HARSH_FAIRNESS.md`](verification/VERIFY_HARSH_FAIRNESS.md) | Speed illusion debunked |

Historical `RESULTS_*.md` / `PHASE_*.md` / design notes and `VERIFY_*.md` reports are archived under `docs/archive/` (`results/`, `phases/`, `notes/`) and `docs/verification/` so the repository root stays clean. Prefer [`experiment-ledger.md`](experiment-ledger.md) and the `v1.11`–`v1.38` atlases (plus open diagnostic/development PRs `#142`–`#176`) in [`docs/`](.) when claims conflict with earlier exploratory phases.
