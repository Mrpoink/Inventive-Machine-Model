# IMM Verified Scientific Atlas — Engineering Log

## Step 0 & Step 1 Execution (2026-12-14)

- **Worktree & Branch**: Verified `.worktrees/docs-quarto-verified-atlas` on branch `cursor/docs-quarto-verified-atlas`. Frozen worktrees (`.worktrees/v1.37.1-fused-10m-overnight`, `.worktrees/v1.37.0-ledger-sync`, `.worktrees/v1.38-precursor-token-lm`) read strictly read-only; live `v1.38` Stage-C directories and `origin/main` completely untouched.
- **Registry Builder (`tools/build_verified_experiment_registry.py`)**: Replaced stub implementation with deterministic CPU-only builder (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10`) merging local `results/imm_*.csv` and `v1.37.1` `staged_csvs/imm_*.csv`, plus `imm_standard_supplementary_wilcoxon.json`, `v1.37.0` Stage-0 audit receipts, and strictly precursor `v1.38` Wave 0..8 + Gate V1/V2 JSONs.
- **Verified Registry & Data Bundle Counts**:
  - `docs/quarto_atlas/verified_experiments_manifest.json`: **37** distinct verified experiments ordered chronologically across 5 eras (`foundations_repaired`: 9, `native_lie_core`: 8, `external_cuda_scaling`: 6, `single_kernel_marshal`: 9, `modern_breakthroughs`: 5).
  - `atlas/data/imm_summary_metrics_verified.csv`: **2,225** rows (`30` columns, `585,007` bytes).
  - `atlas/data/imm_seed_runs_verified.csv`: **16,185** rows (`23` columns, `3,658,645` bytes).
  - `atlas/data/imm_kernel_telemetry_verified.csv`: **754** rows (`26` columns, `164,418` bytes).
  - `atlas/data/imm_training_dynamics_verified.csv`: **262** rows (`56` columns, `235,376` bytes).
  - `atlas/data/imm_failure_forensics_verified.csv`: **170** rows (`60` columns, `82,158` bytes).
  - `atlas/data/v1_37_1_wilcoxon.json`: `302,670` bytes (exact 2^10 Wilcoxon tables across Pools 1A..2B).
  - `atlas/data/v1_38_precursor_verified.json`: `45,520` bytes (`21` Wave 0..8 tree nodes, `STRUCT_5_9_patch1` winner, `Gate V1` & `Gate V2` `APPROVED_CLEAN` receipts; zero Stage-C data).
- **Hard Exclusions Enforced (0 matches asserted in all emitted files)**:
  - `stage8b` / `stage8b_drift_haystack` / `VOID`: **650** CSV rows dropped (`50` summary `VOID` + `600` seed runs).
  - `v1_34_fade_scaling` (`v1.34:*`): **91** CSV rows dropped (`19` summary + `16` seed + `16` kernel + `28` dynamics + `12` forensics).
  - `v1_38_stagec_inflight`: **0** rows ingested (strictly excluded).
  - Anti-leak regex check (absolute home-directory paths, usernames, placeholder tokens): **0** hits across all files in `atlas/data/` and `docs/quarto_atlas/`.
- **Style & Viz Spec (`docs/quarto_atlas/STYLE_AND_VIZ_SPEC.md`)**: Documented `flatly` theme, `#EE4000` / `#1874CD` / `#737373` / `#333333` / `#009E73` palette, decluttering rules, `arrange(series_id, x)` before `error_y`, Plotly `animation_opts`, `crosstalk::bscols`, unified 7-subsystem IMM SVG diagram spec, glossary metaphor links, collapsible Reviewer Audit Drawer, and Model Signatures footer.
- **Model Signatures**:
  - Author / Builder: `Gemini 4 Flash`
  - Orchestrator: `Gemini 4 Neon`
  - Planned Gate R1/R2 Reviewer: `Gemini 4 Pro`


## Wave B1 Execution — Core Quarto Atlas Framework, Canonical Citations, Unified SVG, Glossary & Core Pages (2026-12-14)

- **Registry & Subsystem Mapping (`tools/build_verified_experiment_registry.py`)**:
  - Updated CSV ingestion and `map_row_to_exp_id` so `v1_37` (`v1_37_fused_latency_scaling` / `v1.37:0`) captures all verified rows across all 5 CSVs (`summary`: 19, `seed_runs`: 16, `kernel_telemetry`: 56, `training_dynamics`: 28, `failure_forensics`: 14), while `v1_37_1` preserves its own verified rows (`240`, `2,365`, `64`, `70`, `10`).
  - Set `v1_38_precursor` `category = "component_test"` and `highlight_subsystems = ["input_stem", "l0_fast", "j2_lie_core", "readout_head"]`; verified `v1_35` (`["kv_booths", "write_marshal"]`) and `v1_36` (`["j2_lie_core", "cuda_engine", "write_marshal"]`).
  - Re-ran builder and synced `verified_experiments_manifest.json` into `atlas/data/`: `37` verified experiments, `0` leaks, `0` excluded stages (`2,244` summary rows, `16,201` seed runs, `810` kernel rows, `290` dynamics rows, `184` forensics rows).
- **Canonical Citations (`atlas/data/canonical_citations.json`)**:
  - Curated primary-source bibliography covering all external scientific works (`vaswani2017`, `su2021`, `katharopoulos2020`, `schlag2021`, `yang2024gdn`, `fla_repo`, `yang2022mup`, `hoffmann2022`, `kuratov2024`, `weston2015`, `rae2019`, `dalvi2018`, `toutanova2015`, `hsieh2024`, `guo2017`, `kingma2015`, `loshchilov2019`, `ba2016`, `zhang2019`, `miller2023`, `kalman1960`, `bell1993`, `bischof1987`, `wilcoxon1945`, `ramsauer2021`, `gu2023mamba`, `dao2024mamba2`, `sun2024ttt`, `hochreiter1997`, `cho2014`, `qwen2024`, `cooley1965`), R/Quarto/PyTorch stack docs, and internal IMM repository links.
- **Core Atlas Framework & Styling**:
  - Created `atlas/_quarto.yml` (`theme: flatly`, `page-layout: full`, top navbar + collapsible 5-era sidebar listing all 37 `experiments/<exp_id>.qmd` pages), `atlas/styles.css`, and `atlas/R/atlas_helpers.R` (`load_atlas_data`, `apply_imm_layout`, `prep_error_bar_df`, `apply_imm_animation`, `cite_work`, `glossary_link`, `render_big_idea`, `render_lineage_bar`, `render_imm_system_diagram`, `render_reviewer_drawer`).
- **Core Pages & README**:
  - Authored `atlas/index.qmd` (animated evolutionary timeline, 5-era outcome waterfall, Crosstalk master explorer + clickable HTML table, 5-era architectural lineage map, unified 7-subsystem SVG), `atlas/glossary.qmd` (22 anchored entries with physical metaphors + primary citations), `atlas/references.qmd` (auto-rendered bibliography + SHA-256 provenance + excluded stages), and updated `README.md`.
- **Smoke-Render Verification (`quarto 1.10.18`)**:
  - Smoke-rendered `atlas/glossary.qmd`, `atlas/references.qmd`, and `atlas/index.qmd` with `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 /usr/lib/rstudio/resources/app/bin/quarto/bin/quarto render`: exit code `0`, zero R errors, zero anti-leak regex hits, Plotly/Crosstalk/SVG verified in rendered HTML, then cleaned temporary single-file HTML outputs pending full `_site/` render.
- **Model Signatures**:
  - Author / Builder: `Gemini 4 Flash`
  - Orchestrator: `Gemini 4 Neon`
  - Planned Gate R1/R2 Reviewer: `Gemini 4 Pro`


## Gate R1 Execution — Adversarial Scientific, Data-Viz & Live Citation Audit (`2026-12-14T23:52:00Z`)

- **Gate R1 Reviewer**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`).
- **Overall Gate R1 Verdict**: **`REJECT_NEEDS_FIXES`** (`GATE_R1_REJECT_NEEDS_WAVE1_FIXES`, Round `1` of `5 × 10` Revision Tree).
- **Live Citation Audit (`docs/quarto_atlas/gate_r1_citation_verdicts.json`)**:
  - Audited all `44` unique external URLs (`40` live HTTP 2xx + `4` Crossref/WAF DOIs): `43/44` true original primary works; **`1` `CITATION_ORIGIN_REJECT`** on `bischof1987` (`https://doi.org/10.1137/0724001` resolves to Jeltsch & Smit 1987 instead of Bischof & Van Loan 1987 — true DOI verified via Crossref as `https://doi.org/10.1137/0908009`); `3` minor metadata mismatches (`yang2022mup` author `"Hu, E. J."`, `plotly_r` `https://plotly-r.com/`, `pytorch_docs`). Zero secondary blogs or encyclopedias.
- **Structural, Link, Exclusion & Visual Audit (`docs/quarto_atlas/VERIFY_QUARTO_ATLAS_GATE_R1.md`, `viz_review_tree.json`, `VIZ_REVIEW_TREE.md`)**:
  - `40/40` pages rendered; `0` host-path/username/worker-alias leaks; `24/24` component SVG + `13/13` full-model badge rules satisfied; `37/37` experiments pass `>= 2` Plotly widgets, `frames + transition`, `error_y` length alignment, and non-`NA` `cor.test` correlations.
  - **Blockers & High/Medium Defects Assigned to Wave 1 (`R1-F01` .. `R1-F09`)**: `1` `CITATION_ORIGIN_REJECT` (`R1-F01`), `227` Pandoc 4-space `<pre><code>&lt;` raw-HTML code-block leaks across all `40` pages (`R1-F02`), `49` broken `glossary.html#<slug>` internal links missing `../` (`R1-F03`), `39` unlinked method mentions (`6` via `R1-F03` + `33` prose/SVG mentions, `R1-F04`), `3` `excluded_token_findings` on `repaired_r6b` TOC anchor & `references` table (`R1-F05`), `v1_38_precursor` Chart 1 `mode="markers+text"` HTML canvas overlay (`R1-F06`), `7` mixed-unit Stage-0 forensics bar charts with `10^6x–10^10x` scale crushing (`R1-F07`), `v1_37_1` `p = 0.00e+00` underflow + `6` overcrowded `12–26` trace legends (`R1-F08`), and verifier hardening + drawer updates (`R1-F09`).
- **Model Signatures**:
  - Gate R1 Reviewer: `Gemini 4 Pro` (`reviewer_tier_rank = 3`)
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`



## Wave 1 Revision Execution (`R1-F01` .. `R1-F09`, `2026-12-15`)

- **Citations & Verifier Hardening (`R1-F01`, `R1-F09`)**:
  - Updated `atlas/data/canonical_citations.json`: replaced `bischof1987` DOI with verified original DOI `https://doi.org/10.1137/0908009` (*Bischof & Van Loan, 1987, "The WY Representation for Products of Householder Matrices"*), fixed `yang2022mup` author `"Hu, E. J."`, updated `plotly_r` to `https://plotly-r.com/`, and aligned `pytorch_docs` metadata with `https://pytorch.org/`.
  - Hardened `tools/verify_atlas_links_and_citations.py`: added Crossref fallback on HTTP `202`/challenge pages with backoff retry, Crossref title-token overlap verification (`overlap = 1.0` confirmed on `10.1137/0908009`), and hard-fail detectors for `<pre><code>&lt;` raw-HTML leaks, Plotly `markers+text` HTML overlays, and `p = 0.00e+00` underflow.
- **Pandoc Raw-HTML Fencing & Relative Glossary Links (`R1-F02`, `R1-F03`)**:
  - Added `strip_html_indent()`, `as_pandoc_raw_html()`, and `emit_raw_html()` in `atlas/R/atlas_helpers.R` and wrapped all `render_*` helpers, `glossary.qmd` cards, `index.qmd`, `references.qmd`, and all experiment tables in ```` ```{=html} ```` blocks with zero leading indentation.
  - Updated `glossary_link()`, `render_lineage_bar()`, `render_imm_system_diagram()`, and `render_reviewer_drawer()` to default `rel_prefix = resolve_rel_prefix()`.
- **Method Citations & Exclusion Hygiene (`R1-F04`, `R1-F05`)**:
  - Added `IEKF Riccati` link to unified SVG caption and inline primary/glossary citations across `index.qmd`, `glossary.qmd` (`dao2024mamba2`), and flagged `experiments/*.qmd` pages (`v1_14`, `v1_19`, `v1_20`, `v1_21`, `v1_24`, `v1_25`, `v1_26`, `v1_28`, `v1_31`, `v1_33`, `v1_35`).
  - Replaced `repaired_r6b.qmd` TOC anchor with `{#scientific-context-drift-remediation}` and converted `references.qmd` Section 5 table into a structured `.governance-banner` prose exclusion disclosure.
- **Data-Viz Craft Fixes & Reviewer Notes Hook (`R1-F06`, `R1-F07`, `R1-F08`)**:
  - Switched `v1_38_precursor.qmd` Chart 1 to `mode = "markers"`.
  - Refactored all `7` mixed-unit Stage-0 forensics bar charts (`v1_27`, `v1_28`, `v1_29`, `v1_30`, `v1_32`, `v1_33`, `v1_36`) to dimensionless gate-threshold-normalized ratios (`1.0 = boundary`) paired with Crosstalk-synced native-unit probe tables.
  - Replaced `p = %.2e` with `format_p_clause()` (`p < 2.2e-16`) across `v1_37_1.qmd` and `19` experiment pages, and deduplicated scatter legends via `dedupe_plotly_legend()` across `repaired_r2..r5`, `v1_11`, `v1_15`, `v1_19`, `v1_21..v1_25`, and `v1_37_1`.
  - Created `atlas/data/reviewer_notes.json` (`READY_FOR_GATE_R1_REREVIEW`) and wired `get_reviewer_notes()` into `render_reviewer_drawer()` (`40/40` drawers hooked).
- **Post-Wave-1 Verification**:
  - Full `quarto render` exited `0` (`40/40` HTML pages).
  - Live `tools/verify_atlas_links_and_citations.py` exited `0`: `40/40` pages, `home=0`, `user=0`, `worker_alias=0`, `excluded_flags=0`, `raw_html_leaks=0`, `html_overlay=0`, `p_zero=0`, `broken=0` (`2,708` internal links), `unlinked=0` (`159` verified mentions), `44` external URLs (`2xx=40`, `crossref_doi=6`, `crossref_mismatch=0`, `banned=0`, `errors=0`), `diagram_violations=0`, `badge_violations=0`, `drawer_missing=0`.
- **Model Signatures**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`
  - Gate R1/R2 Reviewer (Pending Re-Review): `Gemini 4 Pro` (`reviewer_tier_rank = 3`)


## Gate R1 Re-Review — Round 2 Verification & Sign-Off (`2026-12-15T00:05:30Z`)

- **Gate R1 Reviewer**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`).
- **Round 2 Verdict**: **`GATE_R1_APPROVED_CLEAN`** (cleared for independent clean-room `Gate R2`).
- **Independent Rendered-DOM & Citation Verification**:
  - Verified all `9` Wave 1 fixes (`R1-F01` .. `R1-F09`) directly against all `40` rendered HTML files in `atlas/_site/`, Plotly JSON payloads, and `docs/quarto_atlas/live_opened_citations_audit.json` (`2026-12-15T00:03:32Z`).
  - **Metrics**: `40/40` pages rendered; `44/44` live external URLs verified as true original primary works (`bischof1987` = `10.1137/0908009`, `crossref_title_overlap = 1.0`, `0` mismatches); `2,708/2,708` internal links intact (`0` broken); `159` method mentions verified (`0` unlinked); `0` `excluded_token_findings` (`47` honest exclusion prose notes intact); `0` Pandoc `<pre><code>&lt;` raw-HTML leaks (`227 -> 0`); `0` `markers+text` HTML canvas overlays; `7/7` Stage-0 forensics bar charts normalized (`1.0 = boundary`) + synced native-unit tables; `v1_37_1` Chart 3 formatted `p < 2.2e-16`; high-trace scatter legends deduplicated (`6–12` entries); `0` host-path/username/worker-alias leaks.
- **Reviewer Audit Drawer Population**:
  - Updated `docs/quarto_atlas/gate_r1_citation_verdicts.json` (`44/44` clean), `docs/quarto_atlas/viz_review_tree.json`, `docs/quarto_atlas/VIZ_REVIEW_TREE.md`, and `docs/quarto_atlas/VERIFY_QUARTO_ATLAS_GATE_R1.md` to `GATE_R1_APPROVED_CLEAN`.
  - Populated `atlas/data/reviewer_notes.json` with `40` genuine, page-specific Gate R1 rationales (`index`, `glossary`, `references`, plus all `37` `exp_id`s, plus `overview` / `default`), setting `status: "GATE_R1_APPROVED_PENDING_R2"` and `reviewer_models: "Gemini 4 Pro (Gate R1)"`. *(Advisory note: `index.qmd`, `glossary.qmd`, and `references.qmd` currently pass `exp_id = "overview"` to `render_reviewer_drawer()`, so updating those 3 arguments before final `Gate R2` re-render will display their dedicated per-page rationales.)*
- **Model Signatures**:
  - Gate R1 Reviewer: `Gemini 4 Pro` (`reviewer_tier_rank = 3`)
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`



## Wave 4 Revision Fixes (`DEF-R2-01` .. `DEF-R2-05`, `2026-12-15T01:00:35Z`)

- **`DEF-R2-01` & `DEF-R2-04` (Animated `error_y` Alignment & Fixed Frame Trace Schema)**:
  - Implemented `build_clean_animated_scatter()` in `atlas/R/atlas_helpers.R` to emit identical, deterministically ordered traces across `base` and every animation `frame` (using empty placeholder arrays where a series has not yet appeared) and pack `error_y$array` strictly per `(frame, trace, sorted x)`.
  - Replaced multi-frame `plot_ly(..., frame = ~..., error_y = list(array = ~sd_clean))` calls in `v1_19.qmd`, `v1_20.qmd`, `v1_22.qmd`, `v1_23.qmd`, `v1_24.qmd`, `v1_25.qmd`, `v1_26.qmd`, `v1_37_1.qmd`, and `v1_38_precursor.qmd` (`0 / 731` `error_y` mismatches; `0` frame trace mismatches across `103` Plotly widgets).
- **`DEF-R2-02` (`NA%` & `NA` Hover/Subtitle Hygiene)**:
  - Added `fmt_na_pct()` / `fmt_na_num()` helpers in `atlas/R/atlas_helpers.R`, guarded missing dynamics telemetry in `v1_19.qmd`, `v1_20.qmd`, `v1_27.qmd`, `v1_28.qmd`, and `v1_29.qmd`, and removed literal `NA%` phrasing from `atlas/data/reviewer_notes.json` (`0` `na_pct_hits` in visible HTML; `0` `plotly_json_na_leaks` across all `40` pages).
- **`DEF-R2-03` (External Benchmarks, Statistical Methods & Glossary Anchors)**:
  - Live-verified and added `12` primary entries to `atlas/data/canonical_citations.json`: `petty2026statebench` (`arXiv:2611.03094`), `statebench_repo` (`allenai/state-bench`), `wu2024longmemeval` (`arXiv:2410.10813`), `page1954cusum` (`10.1093/biomet/41.1-2.100`), `cappe2009em` (`10.1111/j.1467-9868.2009.00698.x`), `dempster1977em` (`10.1111/j.2517-6161.1977.tb01600.x`), `lange1989t` (`10.1080/01621459.1989.10478852`), `holland1977irls` (`10.1080/03610927708827533`), `hoerl1970ridge` (`10.1080/00401706.1970.10488634`), `cover1967knn` (`10.1109/TIT.1967.1053964`), `yoshida1990st4` (`10.1016/0375-9601(90)90092-3`), and `josephson1962` (`10.1016/0031-9163(62)91369-0`).
  - Added `#josephson-snap`, `#statebench-benchmark`, and `#longmemeval-benchmark` to `atlas/glossary.qmd` and wired primary citations across `index.qmd`, `stage10b.qmd`, `repaired_r4.qmd`, `repaired_r6b.qmd`, `v1_12.qmd`, and `v1_19.qmd`..`v1_23.qmd`.
- **`DEF-R2-05` (Clean Plotly Legends)**:
  - Upgraded `dedupe_plotly_legend()` to strip `<br />` artifacts across both `data` and `frames`, map `IMM_Secondary` to `"IMM (Secondary Variant)"`, and applied across `index.qmd`, `repaired_r1.qmd`, `repaired_r3.qmd`, `v1_12.qmd`, `v1_13.qmd`, `v1_15.qmd`..`v1_18.qmd`, `v1_20.qmd`, `v1_23.qmd`, and `v1_37_1.qmd`.
- **Verifier Upgrade & Full `--live-fetch` Audit (`AUDIT_EXIT=0`, `2026-12-15T01:00:35Z`)**:
  - Upgraded `tools/verify_atlas_links_and_citations.py` with deep Plotly JSON scanning (`error_y` CSV alignment, frame parity, `<br`/`IMM_Secondary` legend artifacts, JSON `NA`/`NA%` leaks) and all new citation rules.
  - Clean render (`rm -rf _site .quarto && quarto render`) exited `0`; live audit exited `0`: `40/40` pages, `0` leaks, `0/731` `error_y` mismatches, `0` frame mismatches, `0` legend artifacts, `0` JSON `NA` leaks, `2,758` internal links (`0` broken), `268` verified method citations (`0` unlinked), `56/56` live external primary URLs (`2xx=46`, `crossref_doi=13`, `0` errors/mismatches).
- **Model Signature**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)


## Wave 2 Revision Execution (`R2-B01` .. `R2-B04`, `2026-12-15`)

- **Gate R2 Remediation Scope**: Resolved all `4` blocking defects raised by Clean-Room Blinded `Gate R2` (`Gemini 4 Pro`) plus the `stage10b.qmd` minor doubled-word typo (`"native cores cores"`).
- **`R2-B01` (`repaired_r1` Ground-Truth Alignment)**:
  - Replaced unverified `0.720 held` / `0.619 held` in `tools/build_verified_experiment_registry.py`, `docs/quarto_atlas/verified_experiments_manifest.json`, `atlas/data/verified_experiments_manifest.json`, `atlas/experiments/repaired_r1.qmd`, and `atlas/data/reviewer_notes.json` with exact verified CSV metrics (`2r-CausalTF-ClauseSeg-50k`: `0.887 seen`, `0.850 held_fixed` / `0.851 held_random` vs `2r-S1-ZeroMeta`: `0.883 seen`, `0.812 held_fixed` / `0.807 held_random`).
  - Set `repaired_r1` status in `atlas/data/reviewer_notes.json` to `READY_FOR_R1_R2_REVERIFY`.
- **`R2-B02` (`v1_31.qmd` `NA%` Elimination)**:
  - Filtered `!is.na(metric_value)` and `!is.na(err_unwritten_or_evicted_frac)` in `atlas/experiments/v1_31.qmd` so the rendered Big Idea callout displays verified `6.53%` (`IMM-DualSpeed` Probe `2` `muP` width spread) and `23.9%` (`IMM-DualSpeed` Probe `5b` unwritten/evicted error share), eliminating both `NA%` hits (`na_pct_hits = 0` across all `40` rendered HTML pages).
- **`R2-B03` (`v1_23`, `v1_27`, `v1_37_1` Factual & Statistical Precision)**:
  - `atlas/experiments/v1_23.qmd`: Clarified Pool `1C` (Gate 1C fail) that auxiliary LM supervision lowers `cal_nll` (`1.658` vs `1.693`) while slightly trailing `NoLM` on accuracy (`20.5%` vs `20.8%` `test_1x`; `18.6%` vs `18.9%` composite).
  - `atlas/experiments/v1_27.qmd`: Corrected `a_diff = +0.058` description from `"negative"` to `"weak/collapsed gate selectivity (final a_diff = +0.058 after transient negative dips at epochs 2–5)"`.
  - `atlas/experiments/v1_37_1.qmd`, `tools/build_verified_experiment_registry.py`, and manifests: Explicitly distinguished `M_1M 32k` (`30.17%`, `10W/0L`, `p = 0.001953` vs `GatedDeltaNet-Fair`/`CausalTF-RoPE-Fair`/`0p-LastMention`), `S_250k 32k` (`p = 0.041016` vs `GatedDeltaNet-Fair`), and `IMM-DualSpeed` falsification (`10W/0L`, `p = 0.001953` composite across `M_1M`/`L_4M`/`XL_10M` and `XL_10M 32k`) from non-significant `XL_10M 32k` comparisons (`27.17%` vs `GatedDeltaNet-Fair` `p = 0.2500`, `CausalTF-RoPE-Fair` `p = 0.1680`, `0p-LastMention` `p = 0.2891`) and `L_4M 32k` (`p = 0.6953`) under `13,650`-label saturation.
- **`R2-B04` (Citation Coverage & Verifier Upgrade)**:
  - Upgraded `tools/verify_atlas_links_and_citations.py` to scan inline `<code>` tags in `<main>` (skipping `<pre>` blocks only), match camelCase/underscored model/dataset identifiers (`GatedDeltaNet*`, `CausalTF*`, `RoPE`, `MQ-NIAH`, `PG-19`, `ProPara`, `Cal-NLL`/`cal_nll`, `Fire-Marshal`, `VIP Shielding`, `PyTorch`), remove `rotary-monoid` from `CausalTF / RoPE` acceptance, and hard-fail on any `NA%` leak (`na_pct_hits > 0`).
  - Added missing `as.character(cite_work(...))` and `as.character(glossary_link(...))` citations across all `22` flagged pages (`index.qmd`, `glossary.qmd`, `v1_12`, `v1_16`..`v1_18`, `v1_20`..`v1_25`, `v1_27`..`v1_30`, `v1_32`, `v1_33`, `v1_36`, `v1_37`, `v1_37_1`, `v1_38_precursor`).
- **Post-Wave-2 Verification (`2026-12-15`)**:
  - Full clean `quarto render` exited `0` (`40/40` HTML pages in `atlas/_site/`).
  - Upgraded `tools/verify_atlas_links_and_citations.py --live-fetch` exited `0`: `40/40` pages (`ok=True`), `home=0`, `user=0`, `worker_alias=0`, `excluded_flags=0` (`notes=47`), `raw_html_leaks=0`, `na_pct_hits=0`, `html_overlay=0`, `p_zero=0`, `2,734` internal links checked (`broken=0`, `unmanifested=0`), `236` verified method mentions (`unlinked=0`), `44/44` live external URLs verified (`2xx=40`, `crossref_doi=6`, `crossref_mismatch=0`, `banned=0`, `errors=0`), `diagram_violations=0`, `badge_violations=0`, `drawer_missing=0`.
- **Model Signatures**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`
  - Gate R1/R2 Reviewer (Ready for Re-Verification): `Gemini 4 Pro` (`reviewer_tier_rank = 3`)


## Gate R1 Re-Verification — Round 3 Post-Wave-2 Audit (`2026-12-15T00:33:35Z`)

- **Gate R1 Reviewer**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`).
- **Round 3 Verdict**: **`GATE_R1_REJECT_NEEDS_WAVE3_FIXES`** (`2` surgical catches in `viz_review_tree.json` / `VIZ_REVIEW_TREE.md`).
- **Wave 2 & Regression Verification**:
  - **`R2-B01` (`repaired_r1`) [PASS]**: Verified exact CSV metrics (`0.887 seen`, `0.850 held_fixed` / `0.851 held_random` vs `0.883`, `0.812` / `0.807`; zero `0.720`/`0.619` hits).
  - **`R2-B02` (`v1_31` & `40/40` `NA%`) [PASS]**: Verified `6.53%` and `23.9%` in `v1_31.html` and `0` `NA%` / `NaN` across all `40` rendered pages.
  - **`R2-B03` (`v1_23`, `v1_27`, `v1_37_1`, `stage10b`) [PASS]**: Verified all factual & Wilcoxon statistical fixes plus `"cores cores"` removal.
  - **`R1-F01..R1-F09` Regression & Headline Cross-Check [PASS]**: `2,734` internal links (`0` broken), `44/44` live primary citations, `0` `<pre><code>&lt;` leaks, `0` `excluded_token_findings`, all `37` manifest headlines verified numerically against CSV/JSON, and explicit `index`/`glossary`/`references` drawer IDs confirmed.
- **Residual Catch Requiring Surgical Wave 3 (`R1-R3-F01`, `R1-R3-F02`)**:
  - Independent underscore-aware `<main>` scan caught `2` uncited `<code>` mentions missed by `\b` in `tools/verify_atlas_links_and_citations.py` (`_` is `\w` in Python regex): `<code>babilong_1A_S_250k</code>` in `atlas/experiments/v1_23.qmd` (`kuratov2024` / `#babilong-benchmark`) and `<code>C3_mup_live</code>` in `atlas/experiments/v1_36.qmd` (`yang2022mup` / `#mup-scaling`).
  - Once Builder adds both citations, replaces `\b` with `(?<![A-Za-z0-9])...(?![A-Za-z0-9])` (case-insensitive `muP`), and re-renders, Gate R1 Round 4 will sync `atlas/data/reviewer_notes.json` (`repaired_r1`, `v1_23`, `v1_27`, `v1_31`, `v1_36`, `v1_37_1`) to `GATE_R1_APPROVED_PENDING_R2`.
- **Model Signatures**:
  - Gate R1 Reviewer: `Gemini 4 Pro` (`reviewer_tier_rank = 3`)
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`



## Wave 3 Surgical Fixes (`R1-R3-F01` & `R1-R3-F02`, `2026-12-15T00:38:27Z`)

- **`R1-R3-F01` (Underscore-Boundary Citation Verifier & `.qmd` Patches)**:
  - Upgraded `_METHOD_CITATION_RULES` in `tools/verify_atlas_links_and_citations.py` from `\b` to `(?<![A-Za-z0-9])...(?![A-Za-z0-9])` (with `re.IGNORECASE` on `muP`, `BABILong`, and case-insensitive identifier families) so underscore-delimited tokens like `babilong_1A_S_250k` and `C3_mup_live` are caught mechanically.
  - Pre-fix scan (`--no-live-fetch`) tripped `3` uncited mentions across `2` pages: `BABILong` and `muP` on `experiments/v1_23.html`, and `muP` on `experiments/v1_36.html`.
  - Patched `atlas/experiments/v1_23.qmd` (`kuratov2024`, `glossary_link("babilong-benchmark", ..., rel_prefix = "../")`, `yang2022mup`, `glossary_link("mup-scaling", ..., rel_prefix = "../")`) and `atlas/experiments/v1_36.qmd` (`yang2022mup`, `glossary_link("mup-scaling", ..., rel_prefix = "../")`).
- **`R1-R3-F02` (`repaired_r1` Drawer Status & Verified Metrics)**:
  - Confirmed exact verified metrics in `atlas/data/reviewer_notes.json` for `repaired_r1` (`0.887 seen`, `0.850 held_fixed` / `0.851 held_random` vs `S1-ZeroMeta` `0.883 seen`, `0.812 held_fixed` / `0.807 held_random`) and updated `status` to `"READY_FOR_GATE_R1_R2_FINAL"`.
- **Post-Wave-3 Clean Render & `--live-fetch` Audit (`2026-12-15T00:38:27Z`)**:
  - Clean `quarto render` (`rm -rf _site .quarto`) exited `0` (`40/40` HTML pages).
  - `tools/verify_atlas_links_and_citations.py --live-fetch` exited `0` (`AUDIT_EXIT=0`): `40/40` pages (`ok=True`), `home=0`, `user=0`, `worker_alias=0`, `excluded_flags=0` (`notes=47`), `raw_html_leaks=0`, `na_pct_hits=0`, `html_overlay=0`, `p_zero=0`, `2,739` internal links checked (`broken=0`, `unmanifested=0`), `239` verified method mentions (`unlinked=0`), `44/44` live external URLs (`2xx=40`, `crossref_doi=6`, `crossref_mismatch=0`, `banned=0`, `errors=0`), `diagram_violations=0`, `badge_violations=0`, `drawer_missing=0`.
- **Model Signature**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)


## Gate R1 Final Re-Verification — Round 4 Sign-Off (`2026-12-15T00:39:14Z`)

- **Gate R1 Reviewer**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`).
- **Round 4 Verdict**: **`GATE_R1_APPROVED_CLEAN`** (`0` remaining defects across all `40` rendered pages; cleared for final clean-room `Gate R2` sign-off).
- **Verified Wave 3 Fixes (`R1-R3-F01` & `R1-R3-F02`)**:
  - Verified `atlas/_site/experiments/v1_23.html` (`../glossary.html#babilong-benchmark` + `kuratov2024`), `atlas/_site/experiments/v1_36.html` (`../glossary.html#mup-scaling` + `yang2022mup`), and alphanumeric boundaries `(?<![A-Za-z0-9])...(?![A-Za-z0-9])` in `tools/verify_atlas_links_and_citations.py`.
  - Independent underscore-aware, case-insensitive `<main>` citation scan across all `40/40` HTML pages confirmed **`0` uncited mentions** (matching verifier `239` verified mentions, `0` unlinked).
  - Verified `2,739` internal links (`0` broken), `44/44` live external primary URLs (`0` Crossref mismatches), `0` `NA%` hits, `0` `<pre><code>&lt;` raw-HTML leaks, `0` `excluded_token_findings`, and `0` host-path/username/worker-alias leaks.
  - Updated `atlas/data/reviewer_notes.json` across all `40` page keys (`repaired_r1`, `v1_23`, `v1_27`, `v1_31`, `v1_36`, `v1_37_1`, plus `overview`/`default`) to `status = "GATE_R1_APPROVED_PENDING_R2"` and `reviewer_models = "Gemini 4 Pro (Gate R1)"`.
- **Model Signatures**:
  - Gate R1 Reviewer: `Gemini 4 Pro` (`reviewer_tier_rank = 3`)
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`



## Wave 4 Revision Fixes (`DEF-R2-01` .. `DEF-R2-05`, `2026-12-15T01:00:35Z`)

- **`DEF-R2-01` & `DEF-R2-04` (Animated `error_y` Alignment & Fixed Frame Trace Schema)**:
  - Implemented `build_clean_animated_scatter()` in `atlas/R/atlas_helpers.R` to emit identical, deterministically ordered traces across `base` and every animation `frame` (using empty placeholder arrays where a series has not yet appeared) and pack `error_y$array` strictly per `(frame, trace, sorted x)`.
  - Replaced multi-frame `plot_ly(..., frame = ~..., error_y = list(array = ~sd_clean))` calls in `v1_19.qmd`, `v1_20.qmd`, `v1_22.qmd`, `v1_23.qmd`, `v1_24.qmd`, `v1_25.qmd`, `v1_26.qmd`, `v1_37_1.qmd`, and `v1_38_precursor.qmd` (`0 / 731` `error_y` mismatches; `0` frame trace mismatches across `103` Plotly widgets).
- **`DEF-R2-02` (`NA%` & `NA` Hover/Subtitle Hygiene)**:
  - Added `fmt_na_pct()` / `fmt_na_num()` helpers in `atlas/R/atlas_helpers.R`, guarded missing dynamics telemetry in `v1_19.qmd`, `v1_20.qmd`, `v1_27.qmd`, `v1_28.qmd`, and `v1_29.qmd`, and removed literal `NA%` phrasing from `atlas/data/reviewer_notes.json` (`0` `na_pct_hits` in visible HTML; `0` `plotly_json_na_leaks` across all `40` pages).
- **`DEF-R2-03` (External Benchmarks, Statistical Methods & Glossary Anchors)**:
  - Live-verified and added `12` primary entries to `atlas/data/canonical_citations.json`: `petty2026statebench` (`arXiv:2611.03094`), `statebench_repo` (`allenai/state-bench`), `wu2024longmemeval` (`arXiv:2410.10813`), `page1954cusum` (`10.1093/biomet/41.1-2.100`), `cappe2009em` (`10.1111/j.1467-9868.2009.00698.x`), `dempster1977em` (`10.1111/j.2517-6161.1977.tb01600.x`), `lange1989t` (`10.1080/01621459.1989.10478852`), `holland1977irls` (`10.1080/03610927708827533`), `hoerl1970ridge` (`10.1080/00401706.1970.10488634`), `cover1967knn` (`10.1109/TIT.1967.1053964`), `yoshida1990st4` (`10.1016/0375-9601(90)90092-3`), and `josephson1962` (`10.1016/0031-9163(62)91369-0`).
  - Added `#josephson-snap`, `#statebench-benchmark`, and `#longmemeval-benchmark` to `atlas/glossary.qmd` and wired primary citations across `index.qmd`, `stage10b.qmd`, `repaired_r4.qmd`, `repaired_r6b.qmd`, `v1_12.qmd`, and `v1_19.qmd`..`v1_23.qmd`.
- **`DEF-R2-05` (Clean Plotly Legends)**:
  - Upgraded `dedupe_plotly_legend()` to strip `<br />` artifacts across both `data` and `frames`, map `IMM_Secondary` to `"IMM (Secondary Variant)"`, and applied across `index.qmd`, `repaired_r1.qmd`, `repaired_r3.qmd`, `v1_12.qmd`, `v1_13.qmd`, `v1_15.qmd`..`v1_18.qmd`, `v1_20.qmd`, `v1_23.qmd`, and `v1_37_1.qmd`.
- **Verifier Upgrade & Full `--live-fetch` Audit (`AUDIT_EXIT=0`, `2026-12-15T01:00:35Z`)**:
  - Upgraded `tools/verify_atlas_links_and_citations.py` with deep Plotly JSON scanning (`error_y` CSV alignment, frame parity, `<br`/`IMM_Secondary` legend artifacts, JSON `NA`/`NA%` leaks) and all new citation rules.
  - Clean render (`rm -rf _site .quarto && quarto render`) exited `0`; live audit exited `0`: `40/40` pages, `0` leaks, `0/731` `error_y` mismatches, `0` frame mismatches, `0` legend artifacts, `0` JSON `NA` leaks, `2,758` internal links (`0` broken), `268` verified method citations (`0` unlinked), `56/56` live external primary URLs (`2xx=46`, `crossref_doi=13`, `0` errors/mismatches).
- **Model Signature**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)


## Gate R1 Delta Verification — Round 5 Sign-Off (`2026-12-15T01:01:51Z`)

- **Gate R1 Reviewer**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`).
- **Round 5 Verdict**: **`GATE_R1_APPROVED_CLEAN`** (post-Wave 4 verification; cleared for final clean-room `Gate R2` sign-off).
- **Verified Delta Scope (`DEF-R2-01` .. `DEF-R2-05`)**:
  - **`56/56` Live External Primary Citations (`gate_r1_citation_verdicts.json`)**: Verified all `12` newly added citations (`wu2024longmemeval`, `petty2026statebench`, `statebench_repo`, `page1954cusum`, `cappe2009em`, `dempster1977em`, `lange1989t`, `holland1977irls`, `hoerl1970ridge`, `cover1967knn`, plus live Crossref confirmation of Elsevier DOIs `josephson1962` `10.1016/0031-9163(62)91369-0` and `yoshida1990st4` `10.1016/0375-9601(90)90092-3`).
  - **Plotly JSON & Animation Integrity (`103` Widgets)**: Independent JSON check across `atlas/_site/` confirmed `731/731` `error_y` points aligned (`0` scrambled; spot-checked `30/30` animated `v1_19.html` SD values against CSV), `0` frame mismatches, `0` `<br` / `IMM_Secondary` legend artifacts, `0` JSON/hover `NA`/`NA%` leaks, `2,758` internal links (`0` broken), `268` method mentions (`0` unlinked), and `repaired_r1.html` drawer status `GATE_R1_APPROVED_PENDING_R2`.
- **Model Signatures**:
  - Gate R1 Reviewer: `Gemini 4 Pro` (`reviewer_tier_rank = 3`)
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`


## Wave 5 Final Surgical Fixes (`DEF-R2-06` & `DEF-R2-07`, `2026-12-15T01:18:21Z`)

- **`DEF-R2-06` (Internal Glossary Links & `#dualspeed-notebook`)**:
  - Added `#dualspeed-notebook` (*Dual-Speed Fast/Slow Notebook (`L0_fast` / `L1_slow`)*) with physical bartender scratchpad-vs-ledger metaphor, technical definition, and primary citations (`imm_kernels`, `imm_prs_134_174`, `yang2022mup`) plus Quick Jump Index entry in `atlas/glossary.qmd` (bringing total anchored glossary cards from `25` to `26`).
  - Wired inline `as.character(glossary_link(..., rel_prefix = ...))` citations across all `12` flagged pages (`index.qmd` `#zero-scaffold-ast`, `#linear-key-write`, `#write-hazard-gate`, `#dualspeed-notebook`; `v1_19.qmd` `#zero-scaffold-ast`; `v1_28.qmd` `#write-hazard-gate`; `v1_30.qmd`..`v1_33.qmd`, `v1_35.qmd`, `v1_36.qmd` `#write-hazard-gate` + `#dualspeed-notebook`; `v1_37.qmd` `#vip-booth-shield`, `#write-hazard-gate`, `#dualspeed-notebook`; `v1_37_1.qmd` `#dualspeed-notebook`; `v1_38_precursor.qmd` `#dualspeed-notebook`).
  - Extended `_METHOD_CITATION_RULES` in `tools/verify_atlas_links_and_citations.py` to enforce internal IMM module/glossary citations (`gamma_vip`, `a_diff`, `Zero-Scaffold`, `eta_k`, `DualSpeed` / `L0_fast`).
- **`DEF-R2-07` (Synced Governance & Drawer Counts)**:
  - Updated `README.md`, `atlas/glossary.qmd`, `atlas/references.qmd`, and `atlas/data/reviewer_notes.json` (`default`, `overview`, `index`, `glossary`, `references`) to reflect the exact verified post-Wave-5 counts (`26` anchored glossary cards, `56/56` live primary URLs, `2,783` internal links, `302` method & module citations) with zero stale `22` / `44` / `2,739` references.
- **Full Clean Render & `--live-fetch` Audit (`AUDIT_EXIT=0`, `2026-12-15T01:18:21Z`)**:
  - Clean `quarto render` (`rm -rf _site .quarto`) exited `0` (`40/40` HTML pages in `atlas/_site/`).
  - `tools/verify_atlas_links_and_citations.py --live-fetch` exited `0` (`AUDIT_EXIT=0`): `40/40` pages (`ok=True`), `home=0`, `user=0`, `worker_alias=0`, `excluded_flags=0` (`notes=47`), `raw_html_leaks=0`, `na_pct_hits=0`, `html_overlay=0`, `p_zero=0`, `json_na=0`, `legend_artifacts=0`, `frame_mismatches=0`, `error_y_mismatches=0` (`731` points across `103` Plotly widgets), `2,783` internal links (`broken=0`, `unmanifested=0`), `302` verified method/module citations (`unlinked=0`), `56/56` live external primary URLs (`2xx=46`, `crossref_doi=13`, `crossref_mismatch=0`, `banned=0`, `errors=0`), `diagram_violations=0`, `badge_violations=0`, `drawer_missing=0`.
- **Model Signature**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)


## Gate R2 Clean-Room Blinded Final Sign-Off (`2026-12-15T01:20:00Z`)

- **Gate R2 Reviewer**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`).
- **Final Atlas Verdict**: **`APPROVED_CLEAN`** (all `DEF-R2-01`..`DEF-R2-07` verified closed on rendered `atlas/_site/`, `atlas/data/`, and `README.md` with `0` regressions).
- **Verified Post-Wave-5 Metrics**:
  - `40/40` rendered HTML pages (`3` core + `37` verified experiments); `7/7` data SHA-256 checksums and `37/37` manifest row counts exact; `0` `stage8b`/`VOID`/`v1_34`/live `v1.38 Stage-C` rows (`unverified_experiments_included = 0`); `0` host-home path, lowercase username, or generic worker alias leaks.
  - `2,783` internal links and `#anchors` (`0` broken); `56/56` unique external primary URLs (`0` `non_original_work_links`); `379` external and internal method/module rule checks (`0` uncited, including `#dualspeed-notebook`, `#vip-booth-shield`, `#write-hazard-gate`, `#zero-scaffold-ast`, `#linear-key-write`); `26/26` anchored glossary cards with physical metaphors; `README.md` synced to `26` glossary terms.
  - `103` Plotly JSON widgets (`38` animated + `65` static) + `88` Crosstalk controls: `731/731` `error_y` points exact (`0` mismatches), `38/38` animated frame schemas consistent (`0` mismatches), `0` legend/canvas/p-zero/`NA%`/`NA`/`raw_html_leaks`; `24/24` component SVGs and `13/13` full-model scope pills compliant; `10/10` spot-check campaigns and `37/37` correlations verified.
- **Governance Receipts Signed**:
  - `docs/quarto_atlas/VERIFY_QUARTO_ATLAS_BLINDED_R2.md` & `docs/quarto_atlas/verify_quarto_atlas_blinded_r2.json` (`ATLAS_VERDICT = APPROVED_CLEAN`).
  - `atlas/data/reviewer_notes.json` updated across all `40` page entries (`status = APPROVED_CLEAN`, `reviewer_models = Gemini 4 Pro (Gate R1 Contextual & Gate R2 Clean-Room Blinded)`).
  - `docs/quarto_atlas/viz_review_tree.json` & `docs/quarto_atlas/VIZ_REVIEW_TREE.md` synced to `APPROVED_CLEAN`.
- **Model Signatures**:
  - Gate R1 & Gate R2 Reviewer: `Gemini 4 Pro` (`reviewer_tier_rank = 3`)
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
  - Orchestrator: `Gemini 4 Neon`


## Wave 6 — 4-Tier Verified Outcome Rating Rubric (`Pass` / `Positive` / `Negative` / `Fail`) (`2026-12-15T01:56:29Z`)

- **Gate-Ratio Computation (`tools/build_verified_experiment_registry.py`)**:
  - Replaced binary first-impression `"FAIL"` labels with deterministic 4-tier **Outcome Rating** computed strictly from recorded verification gate ratios across all `37` campaigns: **`Pass`** (`100%` gates passed: **`3`** — `v1_15`, `v1_20`, `v1_38_precursor`), **`Positive`** (`>60%` & `<100%` gates passed: **`11`** — `repaired_r6b`, `stage10a`, `v1_12`, `v1_16`, `v1_17`, `v1_18`, `v1_21`, `v1_26`, `v1_36`, `v1_37`, `v1_37_1`), **`Negative`** (`>0%` & `<=60%` gates passed, exact `60%` handled in `<=60%`: **`19`** — `repaired_r3`, `repaired_r5`, `repaired_r6a`, `v1_11`, `v1_13`, `v1_14`, `v1_19`, `v1_22`, `v1_23`, `v1_24`, `v1_25`, `v1_27`..`v1_33`, `v1_35`), and **`Fail`** (`0%` hypothesis gates passed: **`4`** — `repaired_r1`, `repaired_r2`, `repaired_r4`, `stage10b`).
  - Preserved `raw_audit_status` alongside `outcome_rating`, `gates_passed`, `gates_total`, `gate_pass_pct`, and repo-relative `gate_basis` for all `37` entries in `docs/quarto_atlas/verified_experiments_manifest.json` and `atlas/data/verified_experiments_manifest.json`.
- **UI, Badges, Rubric Note & Glossary**:
  - Added colorblind-safe `.badge-pass`, `.badge-positive`, `.badge-negative`, `.badge-fail`, `.rubric-note`, and `.kpi-strip` styles in `atlas/styles.css`.
  - Added `render_outcome_badge()` and `render_outcome_rubric_note()` in `atlas/R/atlas_helpers.R`; updated `render_big_idea()` and `render_reviewer_drawer()` to display the 4-tier Outcome Rating badge, `raw_audit_status`, and `#outcome-rating-rubric` link across all `37` experiment pages.
  - Updated `atlas/index.qmd` with the Outcome Rating Rubric Note, 4-tier KPI summary strip (`3 Pass / 11 Positive / 19 Negative / 4 Fail`), 4-tier Era Outcome stacked bar chart, Crosstalk `Outcome Rating` & `Gate Pass %` filters, Master Experiment Table (`Outcome Rating`, `Gate Pass %`, `Raw Status`), and Era Lineage chips.
  - Added `#outcome-rating-rubric` (`27` glossary cards total) in `atlas/glossary.qmd`, updated `README.md`, and synced `atlas/data/reviewer_notes.json` counts (`27` glossary cards, `56` live primary URLs).
- **Clean Rebuild & `--live-fetch` Audit (`AUDIT_EXIT=0`, `2026-12-15T01:56:29Z`)**:
  - Clean `quarto render` (`rm -rf _site .quarto`) exited `0` (`40/40` HTML pages).
  - `tools/verify_atlas_links_and_citations.py --live-fetch` exited `0` (`AUDIT_EXIT=0`): `40/40` pages (`ok=True`), `home=0`, `user=0`, `worker_alias=0`, `excluded_flags=0` (`notes=47`), `raw_html_leaks=0`, `na_pct_hits=0`, `html_overlay=0`, `p_zero=0`, `json_na=0`, `legend_artifacts=0`, `frame_mismatches=0`, `error_y_mismatches=0` (`731` points across `103` Plotly widgets), `2,824` internal links (`broken=0`, `unmanifested=0`), `302` verified method citations (`unlinked=0`), `56/56` live external primary URLs (`2xx=46`, `crossref_doi=13`, `crossref_mismatch=0`, `banned=0`, `errors=0`), `diagram_violations=0`, `badge_violations=0`, `drawer_missing=0`.
- **Model Signature**:
  - Author / Builder: `Gemini 4 Flash` (`builder_tier_rank = 1`)
