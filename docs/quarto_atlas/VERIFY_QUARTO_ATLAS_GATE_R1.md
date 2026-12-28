# IMM Verified Scientific Atlas — Gate R1 Adversarial Review Report

- **Gate**: `Gate R1` (Contextual Adversarial Scientific, Data-Visualization & Live Citation Review)
- **Round 1 Timestamp (UTC)**: `2026-12-14T23:52:00Z` (`REJECT_NEEDS_FIXES` — Wave 1 `R1-F01..R1-F09`)
- **Round 2 Timestamp (UTC)**: `2026-12-15T00:05:30Z` (`GATE_R1_APPROVED_CLEAN` — Wave 1 verified)
- **Round 3 Timestamp (UTC)**: `2026-12-15T00:33:35Z` (`GATE_R1_REJECT_NEEDS_WAVE3_FIXES` — `R1-R3-F01..R1-R3-F02`)
- **Round 4 Timestamp (UTC)**: `2026-12-15T00:39:14Z` (`GATE_R1_APPROVED_CLEAN` — Wave 3 verified)
- **Round 5 Delta Verification Timestamp (UTC)**: `2026-12-15T01:01:51Z`
- **Final Gate R1 Verdict**: **`GATE_R1_APPROVED_CLEAN`** (Round `5` of `5 × 10` Revision Tree — `R1-F01..R1-F09`, `R2-B01..R2-B04`, `R1-R3-F01..R1-R3-F02`, and `DEF-R2-01..DEF-R2-05` all verified clean)
- **Reviewer Tier Authority**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`)
- **Primary Audited Inputs**: `docs/quarto_atlas/live_opened_citations_audit.json` (`2026-12-15T01:00:35Z`), `docs/quarto_atlas/gate_r1_citation_verdicts.json` (`56/56`), `docs/quarto_atlas/verified_experiments_manifest.json`, `atlas/data/canonical_citations.json`, `atlas/data/reviewer_notes.json`, and all `40` re-rendered HTML files (`103` Plotly widgets) under `atlas/_site/`.

---

## 1. Executive Defect Ledger (Round 1 -> Round 2)

| Audit Dimension | Expected / Target | Round 1 Observed | Round 2 Verified | Gate Status |
|---|---:|---:|---:|---|
| Rendered HTML Page Inventory | `40` (`index`, `glossary`, `references` + `37` experiments) | `40 / 40` | `40 / 40` | **PASS** |
| Host Path, Username, & Placeholder Worker-Alias Leaks | `0` | `0 / 0 / 0` | `0 / 0 / 0` | **PASS** |
| Excluded Stages (`VOID`, `v1.34`, `v1.38 Stage-C`) in Data / DOM | `0` findings | `3` DOM flags | **`0` findings** (`47` exclusion prose notes) | **PASS** |
| Internal Relative Links & `#fragment` Targets (`2,708` checked) | `0` broken | `49` broken | **`0` broken** (`2,708/2,708`) | **PASS** |
| Method / Dataset / Package Citations in Prose | `0` unlinked | `39` unlinked | **`0` unlinked** (`159` verified) | **PASS** |
| Live External URL Primary-Work Audit (`44` unique URLs) | `44/44` true primary | `1` `CITATION_ORIGIN_REJECT` + `3` minor | **`44/44` true primary** (`0` mismatches) | **PASS** |
| Pandoc 4-Space Raw-HTML `<pre><code>` Corruption | `0` pages | `40` pages (`227` blocks) | **`0` pages (`0` blocks)** | **PASS** |
| Unified IMM 7-Subsystem SVG vs. Full-Model Scope Badge | `24` SVG / `13` badge | `24/24` + `13/13` | `24/24` + `13/13` | **PASS** |
| Plotly Widgets (`>= 2`), Error-Bar Alignment, & Animations | `0` misalignments | `37/37` aligned | `37/37` aligned (`frames + transition`) | **PASS** |
| Visual Ergonomics & Numerical Hygiene | Clean canvas & scales | `1` canvas HTML; `7` crushed; `1` `0.00e+00`; `6` legends | **`0` canvas HTML; `0` crushed; `0` `0.00e+00`; legends deduplicated** | **PASS** |
| Glossary Metaphors (`22` cards) & Audit Drawers (`40` pages) | Intact DOM + Gate R1 notes | Escaped HTML; `Pending` | **All `22` cards intact; `40` page rationales in `atlas/data/reviewer_notes.json`** | **PASS** |

---

## 2. Live External URL Original-Work Audit (`44 / 44` Verified Clean in Round 2)

Full machine-readable per-URL semantic verdicts are recorded in [`docs/quarto_atlas/gate_r1_citation_verdicts.json`](gate_r1_citation_verdicts.json) (`overall_citation_gate_verdict: GATE_R1_CITATIONS_APPROVED_CLEAN`, `44/44` `is_original_primary_work: true`).

### 2.1 Round 1 `CITATION_ORIGIN_REJECT` & Metadata Fixes Verified (`R1-F01`)
- **`bischof1987` RESOLVED**: Replaced wrong DOI `10.1137/0724001` (Jeltsch & Smit, 1987 — `0` hits remaining across `atlas/_site/`) with **`https://doi.org/10.1137/0908009`** (Bischof & Van Loan, 1987, *The WY Representation for Products of Householder Matrices*, *SIAM J. Sci. Stat. Comput.*, 8(1), s2–s13). Verified via live Crossref fallback (`crossref_http_status = 200`, `crossref_title_overlap = 1.0`).
- **`yang2022mup` RESOLVED**: Author typo corrected to `"Hu, E. J."` matching `https://arxiv.org/abs/2203.03466`.
- **`plotly_r` RESOLVED**: URL updated to Sievert (2020) canonical book `https://plotly-r.com/` (live HTTP `200`, exact title match).
- **`pytorch_docs` RESOLVED**: Title/authors aligned cleanly to `"PyTorch Foundation — PyTorch"` (`https://pytorch.org/`, live HTTP `200`).
- **Verifier Hardening Confirmed**: `tools/verify_atlas_links_and_citations.py` now invokes Crossref fallback on HTTP `202` (IEEE) and challenge HTML (`Client Challenge` / `Just a moment`) and asserts Crossref title-token overlap (`crossref_title_mismatches = []`).

### 2.3 Remaining `40 / 44` Primary Works Verified Clean
- **arXiv Preprints (`22` URLs)**: All `22` arXiv links (`1406.1078` Cho, `1412.6980` Kingma & Ba, `1502.05698` Weston, `1607.06450` Ba, `1706.03762` Vaswani, `1706.04599` Guo, `1711.05101` Loshchilov & Hutter, `1910.07467` Zhang & Sennrich, `1911.05507` Rae, `2006.16236` Katharopoulos, `2008.02217` Ramsauer, `2102.11174` Schlag, `2104.09864` Su, `2203.15556` Hoffmann, `2312.00752` Gu & Dao, `2404.06654` Hsieh, `2405.21060` Dao & Gu, `2406.10149` Kuratov, `2407.04620` Sun, `2412.06464` Yang et al., `2412.15115` Qwen Team) returned HTTP `200` with exact `citation_title` and `citation_author` matches.
- **ACL Anthology (`2` URLs)**: `https://aclanthology.org/N18-1144/` (Dalvi et al., 2018) and `https://aclanthology.org/W15-4007/` (Toutanova & Chen, 2015) returned HTTP `200` with exact `citation_title` and authors.
- **Publisher DOIs (`5` valid DOIs)**:
  - `10.1090/S0025-5718-1965-0178586-1` (Cooley & Tukey, 1965), `10.1115/1.3662552` (Kalman, 1960), and `10.1162/neco.1997.9.8.1735` (Hochreiter & Schmidhuber, 1997) verified via Crossref fallback.
  - `10.1109/9.250476` (Bell & Cathey, 1993 — IEEE returned HTTP `202` empty WAF shell) and `10.2307/3001968` (Wilcoxon, 1945 — JSTOR returned HTTP `200` `"Client Challenge"`) were independently live-verified by `Gemini 4 Pro` via `api.crossref.org` and confirmed exact.
- **Original Essay, Software Docs & Official Repos (`11` URLs)**: `evanmiller.org/attention-is-off-by-one.html` (original Softmax+1 essay, not secondary), `fla-org/flash-linear-attention`, `ggplot2.tidyverse.org`, `quarto.org`, `rstudio.github.io/crosstalk`, `www.tidyverse.org`, and all `6` canonical `Mrpoink/Inventive-Machine-Model` GitHub URLs returned HTTP `200` with exact titles. Zero banned secondary domains (`wikipedia.org`, `medium.com`, etc.).

---

## 3. Root-Cause Diagnosis of DOM, Link, Citation & Visualization Defects

### 3.1 Pandoc 4-Space Indentation Raw-HTML Code-Block Leak (`227` leaks across `40/40` pages)
- **Root Cause**: `atlas/R/atlas_helpers.R`, `atlas/glossary.qmd`, `atlas/index.qmd`, `atlas/references.qmd`, and all `37` `atlas/experiments/*.qmd` emit multi-level `htmltools::div(...)` trees via `cat(as.character(...))` inside `results='asis'` chunks. Because `htmltools` pretty-prints with 2-space indentation per level, elements nested `>= 2` levels (`>= 4` leading spaces) are parsed by Pandoc CommonMark as verbatim indented code blocks (`<pre><code>&lt;...`).
- **Measured Impact**: `45` broken HTML blocks in `glossary.html` (all `22` card headers/badges/citations), `8` in `index.html`, `1` in `references.html`, and `4–5` per experiment page (`big-idea-badge`, `audit-pill`, `lineage-bar` pills, `imm-svg-caption` link, and the entire `<ul>` inside every `<details class="reviewer-audit-drawer">`).

### 3.2 `49` Broken Internal Links (Plus Hidden Unescaped Links)
- **Root Cause**: `glossary_link(term_id, label, rel_prefix = "")` in `atlas/R/atlas_helpers.R` defaults `rel_prefix = ""` rather than calling `resolve_rel_prefix()`, and `experiments/*.qmd` omitted `rel_prefix = "../"` on `49` inline calls—producing `experiments/glossary.html#<slug>` (`Target file does not exist`).
- **Verification**: All `18` referenced `#slug` anchors (`babilong-benchmark`, `bar-overflow-sink`, `cal-nll-ece`, `chinchilla-scaling`, `dead-slot-collapse`, `fire-marshal-clicker`, `gated-deltanet`, `iekf-riccati`, `linear-key-write`, `mup-scaling`, `o1-state`, `pg19-corpus`, `rope-transformer`, `rotary-monoid`, `spd8-packing`, `vip-booth-shield`, `wilcoxon-signed-rank`, `write-hazard-gate`) exist inside `glossary.html` once `../` is prepended. (Note: `v1_12..v1_18` also have `glossary_link(...)` without `rel_prefix` trapped inside `<pre><code>` blocks that will activate as `<a>` tags once `R1-F02` is fixed.)

### 3.3 `39` Unlinked Method / Benchmark Mentions
- **`6` mentions** are resolved automatically once `../glossary.html#<slug>` is restored (`R1-F03`).
- **`33` truly uncited mentions**:
  - `17` `IEKF` mentions on `experiments/*.qmd` (`v1_11, v1_13, v1_18, v1_20, v1_25..v1_33, v1_35..v1_38_precursor`), partly emitted inside the unified SVG text `"SO(n) / IEKF / SPD8"` on pages lacking `kalman1960`/`bell1993` or `#iekf-riccati`.
  - `8` `BABILong` mentions (`v1_20, v1_21, v1_24, v1_25, v1_26, v1_28, v1_31, v1_33`) missing `kuratov2024` / `#babilong-benchmark`.
  - `2` `Wilcoxon` mentions (`v1_14`, `v1_19`) missing `wilcoxon1945` / `#wilcoxon-signed-rank`.
  - `1` `Mamba` mention on `glossary.qmd` (`gated-deltanet` card mentions `Mamba2` without `dao2024mamba2`).
  - `5` mentions on `index.qmd` (`BABILong`, `ProPara`, `FB15k-237`, `Wilcoxon`, `Qwen` appearing in manifest table titles without prose citations to `kuratov2024`, `dalvi2018`, `toutanova2015`, `wilcoxon1945`, `qwen2024`).

### 3.4 `3` `excluded_token_findings`
- `experiments/repaired_r6b.html` (`zone: link_href`, token `stage8b`): Section heading `## Scientific Context & VOID \`stage8b\` Remediation` auto-generates TOC anchor `#scientific-context-void-stage8b-remediation`. Fix by setting `{#scientific-context-drift-remediation}` and removing `stage8b` from the heading text while keeping the honest prose exclusion note.
- `references.html` (`zone: table`, tokens `stage8b` and `v1_34_fade_scaling`): Section 5 renders excluded stages in a `<table>`. Replace with a structured `.governance-banner` prose disclosure containing explicit exclusion cues (`quarantined`, `excluded`, `intercepted`, `0 rows ingested`).

### 3.5 Data-Visualization Ergonomics, Correlations & Precision Findings
- **`v1_38_precursor.qmd` Chart 1 (`chart-wave-anim`)**: Uses `mode = "markers+text"` with `text = ~hover_txt`, stamping raw multi-line HTML (`<b>Node 0</b> (Wave 0)<br><code>...`) onto canvas points across all `9` animation frames. Switch to `mode = "markers"`.
- **Mixed-Unit Scale Crushing (`v1_27`, `v1_28`, `v1_29`, `v1_30`, `v1_32`, `v1_33`, `v1_36`)**: Stage-0 forensics bar charts place `~145 ms` Probe 3 latency, `%` Probe 2 width spread, `[0,1]` accuracies/fractions, and `~1e-8` Probe 1A/1B diffs on a single linear y-axis (max/min ratio `6.1e6x` to `1.34e10x`), crushing accuracy and parity bars to 0 pixels. Split by unit class or plot normalized gate margins + clean probe table.
- **`v1_37_1.qmd` Chart 3 (`p = 0.00e+00`)**: OLS slope p-value underflows to `0.00e+00` in subtitle; format `< 2.2e-16`.
- **Overcrowded Scatter Legends (`11–26` traces)**: `repaired_r2` (`26`), `v1_22` (`24`), `v1_23` (`22`), `repaired_r4` (`21`), `v1_15` (`21`), `v1_19` (`12`), `v1_11` (`12`), `v1_16` (`12`), `v1_37_1` (`12`) repeat model names 4–5 times in the legend due to crossing `color` + `symbol` + `name`. Group cleanly via `legendgroup` / `showlegend`.
- **Verified Positives**: All `37` experiment pages compute genuine `cor.test` (`Pearson r`, `Spearman rho`, `p-value`) with zero `NA`/`NaN` values; all `37` include `>= 2` Plotly widgets with `frames + transition` (`750ms/450ms`), aligned `error_y` arrays, white canvas (`#FFFFFF`), zero vertical gridlines, and external right-side legends (`x = 1.02`). All `24` `component_test` pages display the unified 7-subsystem SVG with exact manifest highlights, and all `13` `full_model_benchmark` pages cleanly omit the SVG in favor of the scope pill.

---

## 4. Wave 1 Verification Sign-Off (`R1-F01` .. `R1-F09` — ALL VERIFIED CLEAN IN ROUND 2)

1. **`R1-F01` [VERIFIED CLEAN]**: `bischof1987` updated to `https://doi.org/10.1137/0908009` (`0` hits of `10.1137/0724001`; Crossref title overlap `1.0`), `yang2022mup` author fixed to `"Hu, E. J."`, `plotly_r` updated to `https://plotly-r.com/`, `pytorch_docs` aligned, and Crossref fallback + title-overlap enforcement added to `tools/verify_atlas_links_and_citations.py`.
2. **`R1-F02` [VERIFIED CLEAN]**: `as_pandoc_raw_html()` / `emit_raw_html()` in `atlas/R/atlas_helpers.R` eliminates all `227` Pandoc 4-space `<pre><code>&lt;` leaks (`0` leaks across all `40` rendered HTML files; all `22` glossary cards and `40` audit drawers render clean HTML DOM).
3. **`R1-F03` [VERIFIED CLEAN]**: `glossary_link()` defaults to `resolve_rel_prefix()` and all nested calls pass `rel_prefix = "../"`; independent HTMLParser check across `2,708` internal links confirms **`0` broken links**.
4. **`R1-F04` [VERIFIED CLEAN]**: All `39` unlinked method/dataset mentions resolved (`159` verified mentions, **`0` unlinked** across all `40` pages, including `index.html`, `glossary.html`, and all `37` experiments).
5. **`R1-F05` [VERIFIED CLEAN]**: `repaired_r6b.html` uses `#scientific-context-drift-remediation` (`0` `stage8b` in `href=`) and `references.html` Section 5 uses a `.governance-banner` prose disclosure (`0` `excluded_token_findings`, `47` honest exclusion prose notes preserved).
6. **`R1-F06` [VERIFIED CLEAN]**: `v1_38_precursor.html` Chart 1 and all `9` frames verified `mode = "markers"` (`0` canvas HTML overlays).
7. **`R1-F07` [VERIFIED CLEAN]**: All `7` Stage-0 forensics bar charts (`v1_27, v1_28, v1_29, v1_30, v1_32, v1_33, v1_36`) normalized cleanly to `Ratio to Gate Threshold (1.0 = Boundary)` (`min = 2.13e-6`..`0.234`, `max = 1.27`..`2.96`) paired with Crosstalk-synced native-unit HTML tables.
8. **`R1-F08` [VERIFIED CLEAN]**: `v1_37_1.html` Chart 3 formats `p < 2.2e-16` (`0` `0.00e+00` hits) and `dedupe_plotly_legend()` trims high-trace scatter legends (`repaired_r2`, `repaired_r4`, `v1_15`, `v1_19`, `v1_22`: `6` entries; `v1_23`: `12` unique variants).
9. **`R1-F09` [VERIFIED CLEAN]**: `tools/verify_atlas_links_and_citations.py` blocks raw-HTML escapes, canvas overlays, `0.00e+00`, and Crossref mismatches; `atlas/data/reviewer_notes.json` populated with `40` page-specific Gate R1 rationales (`GATE_R1_APPROVED_PENDING_R2`, signed `Gemini 4 Pro (Gate R1)`). *(Advisory note for final Gate R2 re-render: `index.qmd`, `glossary.qmd`, and `references.qmd` currently pass `exp_id = "overview"` to `render_reviewer_drawer()`—switching those 3 calls to `"index"`, `"glossary"`, `"references"` surfaces their dedicated rationales in `reviewer_notes.json`, while `"overview"` cleanly carries the Gate R1 pass status in the meantime.)*

---

## 5. Round 3 Re-Verification (Post-Wave 2, `2026-12-15T00:33:35Z`) — `REJECT_NEEDS_WAVE3_FIXES`

### 5.1 Wave 2 Fixes & `R1-F01..R1-F09` Regression Checks Verified Clean
- **`R2-B01` (`repaired_r1`) [PASS]**: Verified directly against `atlas/data/imm_summary_metrics_verified.csv`, `verified_experiments_manifest.json`, and `atlas/_site/experiments/repaired_r1.html` (`2r-CausalTF-ClauseSeg-50k`: `0.887` seen, `0.850` `held_fixed` / `0.851` `held_random` vs `2r-S1-ZeroMeta`: `0.883` seen, `0.812` `held_fixed` / `0.807` `held_random`; `0` occurrences of `0.720` or `0.619`).
- **`R2-B02` (`v1_31` & All-Page `NA%` Scan) [PASS]**: `atlas/_site/experiments/v1_31.html` Big Idea body displays verified `6.53%` (`IMM-DualSpeed` Probe `2` `max_width_spread_pct = 6.5345%`) and `23.9%` (`IMM-DualSpeed` Probe `5b` `err_unwritten_or_evicted_frac = 0.2393`); independent visible-text scan across all `40/40` pages confirms `0` `NA%`, `NaN`, `± NA`, or `p = NA` hits.
- **`R2-B03` (`v1_23`, `v1_27`, `v1_37_1`, `stage10b`) [PASS]**:
  - `v1_23.html`: Pool `1C` clarifies auxiliary LM lowers `cal_nll` (`1.658` vs `1.693`) while trailing `NoLM` on accuracy (`20.5%` vs `20.8%` `test_1x`; `18.6%` vs `18.9%` composite).
  - `v1_27.html`: States `weak/collapsed gate selectivity (final a_diff = +0.058 after transient negative dips at epochs 2–5)`.
  - `v1_37_1.html`: Headline & body cleanly separate `M_1M 32k` (`30.17%`, `10W/0L`, `p = 0.001953`), `S_250k 32k` (`p = 0.0410`), and `IMM-DualSpeed` falsification (`10W/0L`, `p = 0.001953`) from non-significant `XL_10M 32k` (`27.17%` vs `GatedDeltaNet-Fair` `p = 0.2500`, `CausalTF-RoPE-Fair` `p = 0.1680`, `0p-LastMention` `p = 0.2891`) under `13,650`-label saturation.
  - `stage10b.html`: Doubled-word `"cores cores"` typo removed.
- **`R1-F01..R1-F09` Regression & Core Drawer IDs [PASS]**: `0` broken links (`2,734` checked), `0` `<pre><code>&lt;` leaks, `0` `0.00e+00`, `0` `excluded_token_findings`, `44/44` live primary external URLs, `0` host-path/username/worker-alias leaks; `index.html`, `glossary.html`, and `references.html` now pass their own explicit `Experiment ID` (`index`, `glossary`, `references`).
- **37-Page Headline Numeric Cross-Check [PASS]**: All decimal metrics across all `37` `big_idea_headline` strings verified against `atlas/data/*_verified.csv`, `v1_37_1_wilcoxon.json`, and `v1_38_precursor_verified.json`.

### 5.2 Blocking Residual Defects (`R1-R3-F01` & `R1-R3-F02`) Requiring Surgical Wave 3
1. **`R1-R3-F01` [BLOCKER_UNCITED_METHODS — 2 Residual Underscore `<code>` Mentions + Verifier Regex]**:
   - Independent underscore-aware `<main>` scan (treating `_` as a separator rather than `\w`) caught **`2` uncited method/benchmark mentions** missed by `tools/verify_atlas_links_and_citations.py`:
     * `experiments/v1_23.qmd` (`v1_23.html`): Mentions `<code>babilong_1A_S_250k</code>` (plus `babilong_1A_d256_L_4M`, `babilong_1B_S_250k`, `BABILong`) with **zero** link to `kuratov2024` / `weston2015` or `glossary.html#babilong-benchmark`.
     * `experiments/v1_36.qmd` (`v1_36.html`): Mentions `<code>C3_mup_live</code>` (plus `mup_width_invariance_1000init`, `C3 muP`) with **zero** link to `yang2022mup` or `glossary.html#mup-scaling`.
   - **Verifier Root Cause**: `tools/verify_atlas_links_and_citations.py` uses Python `\bBABILong\b` and `\bmuP\b`, where `_` is a word character (`\w`). Replace `\b` word boundaries in `_METHOD_CITATION_RULES` with `(?<![A-Za-z0-9])...(?![A-Za-z0-9])` (and case-insensitive `muP`) so underscored code identifiers are caught automatically.
2. **`R1-R3-F02` [GOVERNANCE_RECEIPTS — Reviewer Drawer Sync]**:
   - `atlas/data/reviewer_notes.json` currently leaves `repaired_r1` at `status = "READY_FOR_R1_R2_REVERIFY"`. Once Builder patches `R1-R3-F01` and re-renders `_site/`, Gate R1 Round 4 will update `repaired_r1`, `v1_23`, `v1_27`, `v1_31`, `v1_36`, and `v1_37_1` to `"GATE_R1_APPROVED_PENDING_R2"` with accurate post-Wave-2/3 rationales.

---

## 6. Round 4 Final Verification Sign-Off (`2026-12-15T00:39:14Z`) — `GATE_R1_APPROVED_CLEAN`

- **`R1-R3-F01` [VERIFIED CLEAN]**:
  - `atlas/_site/experiments/v1_23.html` now links `../glossary.html#babilong-benchmark` and `kuratov2024` (`2406.10149`).
  - `atlas/_site/experiments/v1_36.html` now links `../glossary.html#mup-scaling` and `yang2022mup` (`2203.03466`).
  - `tools/verify_atlas_links_and_citations.py` uses alphanumeric boundary anchors `(?<![A-Za-z0-9])...(?![A-Za-z0-9])`; both the upgraded verifier (`239` verified mentions, `0` unlinked) and an independent case-insensitive underscore-aware `<main>` DOM scan across all `40` rendered HTML pages confirm **`0` uncited mentions**.
- **`R1-R3-F02` [VERIFIED CLEAN]**:
  - Synced `atlas/data/reviewer_notes.json` across all `40` pages (`repaired_r1`, `v1_23`, `v1_27`, `v1_31`, `v1_36`, `v1_37_1`, plus `overview`/`default`) to `status = "GATE_R1_APPROVED_PENDING_R2"` and `reviewer_models = "Gemini 4 Pro (Gate R1)"`.
- **Final Round 4 Verified Totals**: `40/40` pages, `44/44` live primary external URLs (`0` rejects, `0` Crossref mismatches), `2,739` internal links (`0` broken), `239` method citations (`0` unlinked), `0` `NA%` hits, `0` `<pre><code>&lt;` raw-HTML leaks, `0` `excluded_token_findings` (`47` exclusion notes intact), `0` canvas HTML overlays, `0` host-path/username/worker-alias leaks.

---

## 7. Round 5 Delta Verification Sign-Off (`2026-12-15T01:01:51Z`) — `GATE_R1_APPROVED_CLEAN`

- **12 Newly Added External Primary Citations (`44 -> 56`, `DEF-R2-03`) [VERIFIED CLEAN]**:
  - `wu2024longmemeval` (`arXiv:2410.10813`), `petty2026statebench` (`arXiv:2611.03094`), `statebench_repo` (`allenai/state-bench`), `page1954cusum` (`10.1093/biomet/41.1-2.100`), `cappe2009em` (`10.1111/j.1467-9868.2009.00698.x`), `dempster1977em` (`10.1111/j.2517-6161.1977.tb01600.x`), `lange1989t` (`10.1080/01621459.1989.10478852`), `holland1977irls` (`10.1080/03610927708827533`), `hoerl1970ridge` (`10.1080/00401706.1970.10488634`), and `cover1967knn` (`10.1109/TIT.1967.1053964`) verified via live HTTP `200` / Crossref fallback (`0` mismatches).
  - Live Gate R1 Crossref API queries confirmed both Elsevier `linkinghub` DOIs: `josephson1962` (`10.1016/0031-9163(62)91369-0` -> *Possible new effects in superconductive tunnelling*, *Physics Letters* 1(7), 251–253, 1962) and `yoshida1990st4` (`10.1016/0375-9601(90)90092-3` -> *Construction of higher order symplectic integrators*, *Physics Letters A* 150(5–7), 262–268, 1990). Updated [`docs/quarto_atlas/gate_r1_citation_verdicts.json`](gate_r1_citation_verdicts.json) to **`56/56` `is_original_primary_work: true`**.
- **Plotly JSON & Animation Integrity (`DEF-R2-01`, `DEF-R2-02`, `DEF-R2-04`, `DEF-R2-05`) [VERIFIED CLEAN]**:
  - Independent JSON inspection across all **`103` Plotly widgets** confirmed `731/731` `error_y` points aligned (`0` mismatches; spot-verified `30/30` animated `v1_19.html` SD points match CSV exact values), `0` frame trace schema mismatches, `0` `<br` / `IMM_Secondary` legend artifacts, and `0` hover/JSON `NA`/`NA%` leaks.
  - Confirmed `repaired_r1.html` drawer displays `GATE_R1_APPROVED_PENDING_R2` alongside `2,758` internal links (`0` broken) and `268` method citations (`0` unlinked).

---

## Model Signatures

| Role | Model | Tier Rank | Assertion |
|---|---|---:|---|
| Gate R1 Reviewer | `Gemini 4 Pro` | `3` | `reviewer_tier_rank [3] > builder_tier_rank [1]` |
| Author / Builder | `Gemini 4 Flash` | `1` | Build & Wave 1 remediation |
| Orchestrator | `Gemini 4 Neon` | `—` | Multi-wave governance & gate dispatch |
