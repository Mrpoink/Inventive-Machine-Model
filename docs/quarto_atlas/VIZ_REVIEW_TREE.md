# IMM Verified Scientific Atlas — 5 × 10 Revision Tree

- **Tree Budget**: `MAX_MAJOR_REVIEWS = 5` | `MAX_PAGE_OR_VIZ_FIXES_PER_REVIEW = 10`
- **Current Round**: `Round 5 (Gate R1) + Clean-Room Blinded Gate R2 Confirmation (Post-Wave 5)`
- **Current Status**: `APPROVED_CLEAN`
- **Reviewer Signature**: `Gemini 4 Pro` (`reviewer_tier_rank = 3 > builder_tier_rank = 1 [Gemini 4 Flash]`)
- **Orchestrator Model**: `Gemini 4 Neon`

---

## Round 1 — Gate R1 Contextual Scientific, Data-Viz & Live Citation Review (`2026-12-14T23:52:00Z`)

- **Verdict**: `GATE_R1_REJECT_NEEDS_WAVE1_FIXES` (`9 / 10` fix slots allocated for Wave 1)
- **Live Citation Audit**: `44` unique external URLs audited (`43` true original primary works; `1` **`CITATION_ORIGIN_REJECT`** [`bischof1987`]; `3` minor metadata mismatches [`yang2022mup`, `plotly_r`, `pytorch_docs`]; `0` secondary blogs/encyclopedias).
- **DOM & Link Audit**: `40/40` pages rendered; `0` host-path leaks; `0` username leaks; `0` placeholder worker-alias hits; **`227`** Pandoc 4-space `<pre><code>&lt;` raw-HTML code-block leaks across all `40` pages; **`49`** broken internal `glossary.html#<slug>` links; **`39`** unlinked method mentions; **`3`** `excluded_token_findings`; **`1`** Plotly raw-HTML canvas overlay (`v1_38_precursor`); **`7`** forensics bar charts with `10^6x–10^10x` mixed-unit crushing; **`1`** `p = 0.00e+00` underflow (`v1_37_1`); **`6`** plots with 12–26 duplicate legend traces.

| Priority | Fix ID | Severity | Root Cause & Exact Wave 1 Action |
|---:|---|---|---|
| 1 | `R1-F01` | `BLOCKER_CITATION_ORIGIN_REJECT` | Replace `bischof1987` wrong DOI `10.1137/0724001` (Jeltsch & Smit 1987) with verified primary DOI `https://doi.org/10.1137/0908009` (Bischof & Van Loan 1987); fix `yang2022mup` author `"Hu, E. J."` & `plotly_r` URL `https://plotly-r.com/`; harden Crossref fallback on HTTP `202`/challenge pages and verify Crossref title similarity. |
| 2 | `R1-F02` | `BLOCKER_DOM_RENDERING` | Wrap raw HTML helpers/tables/cards (`atlas/R/atlas_helpers.R`, `glossary.qmd`, `index.qmd`, `references.qmd`, 37 `experiments/*.qmd`) in ```` ```{=html} ```` / `knitr::raw_html()` or strip 4-space indentation to eliminate all `227` `<pre><code>&lt;` blocks across all `40` HTML pages. |
| 3 | `R1-F03` | `BLOCKER_BROKEN_LINKS` | Default `glossary_link(..., rel_prefix = resolve_rel_prefix())` and pass `rel_prefix = "../"` in all `experiments/*.qmd` pages so all `49` broken `experiments/glossary.html#<slug>` links resolve cleanly to `../glossary.html#<slug>` (all 18 target anchors verified present). |
| 4 | `R1-F04` | `BLOCKER_UNCITED_METHODS` | Resolve all `39` unlinked method mentions: `6` resolved via `R1-F03`, plus explicit prose/card links for `BABILong`/`ProPara`/`FB15k-237`/`Wilcoxon`/`Qwen` on `index.qmd`, `dao2024mamba2` on `glossary.qmd`, and `IEKF`/`BABILong`/`Wilcoxon` across `experiments/*.qmd`. |
| 5 | `R1-F05` | `BLOCKER_EXCLUDED_TOKENS` | Remove `stage8b` from `repaired_r6b.qmd` heading `#anchor` slug (`{#scientific-context-drift-remediation}`) while keeping honest prose exclusion note; convert `references.qmd` Section 5 excluded-stages `<table>` into a structured `.governance-banner` prose disclosure (`0` table-zone flags). |
| 6 | `R1-F06` | `HIGH_VIZ_DEFECT` | Change `v1_38_precursor.qmd` Chart 1 (`chart-wave-anim`) from `mode = "markers+text"` to `mode = "markers"` so raw HTML `hover_txt` stops painting onto canvas markers across all 9 frames. |
| 7 | `R1-F07` | `HIGH_VIZ_DEFECT` | Refactor mixed-unit Stage-0 forensics bar charts on `v1_27`, `v1_28`, `v1_29`, `v1_30`, `v1_32`, `v1_33`, and `v1_36` (which currently mix `~145 ms`, `%`, `[0,1]`, and `~1e-8` on one linear axis) into unit-consistent panels / normalized gate margins + probe table. |
| 8 | `R1-F08` | `MEDIUM_VIZ_POLISH` | Format `< 2.2e-16` instead of `p = 0.00e+00` in `v1_37_1.qmd` Chart 3; deduplicate 12–26 item scatter legends in `repaired_r2`, `repaired_r4`, `v1_15`, `v1_19`, `v1_22`, and `v1_23`. |
| 9 | `R1-F09` | `GOVERNANCE_RECEIPTS` | Extend `tools/verify_atlas_links_and_citations.py` to block `<pre><code>&lt;` leaks, `markers+text` HTML overlays, and `p = 0.00e+00`; re-render full `_site` and submit for Gate R1 re-audit before populating final signed Reviewer Audit Drawers. |

---

## Round 2 — Gate R1 Re-Review After Wave 1 (`2026-12-15T00:05:30Z`)

- **Verdict**: **`GATE_R1_APPROVED_CLEAN`** (`0 / 10` remaining defects; all `9` Wave 1 fixes `R1-F01`..`R1-F09` verified directly in rendered `atlas/_site/` DOM, Plotly JSON payloads, and live external citation fetches).
- **Verified Round 2 Metrics**:
  - `40/40` pages rendered; `0` host-path, username, or placeholder worker-alias leaks.
  - `44/44` live external URLs verified as true original primary works (`40` HTTP 2xx + `6` Crossref DOI verified, `0` Crossref title mismatches, `0` secondary blogs/encyclopedias; `bischof1987` updated to `10.1137/0908009`, `yang2022mup` author `"Hu, E. J."`, `plotly_r` `https://plotly-r.com/`, `pytorch_docs` aligned).
  - `0` Pandoc `<pre><code>&lt;` raw-HTML code-block escapes (`227 -> 0`); all `40` Reviewer Audit Drawers populated in `atlas/data/reviewer_notes.json` (`GATE_R1_APPROVED_PENDING_R2`).
  - `2,708` internal links checked, `0` broken (`49 -> 0`); `159` method mentions verified, `0` unlinked (`39 -> 0`); `0` `excluded_token_findings` (`3 -> 0`, `47` honest prose exclusion notes intact).
  - `0` Plotly canvas HTML overlays (`v1_38_precursor` `mode = "markers"`), `0` scale-crushed forensics charts (`v1_27..v1_30, v1_32, v1_33, v1_36` normalized to `Ratio to Gate Threshold (1.0 = Boundary)` + native-unit Crosstalk HTML tables), `0` `0.00e+00` underflows (`v1_37_1` formatted `p < 2.2e-16`), and deduplicated legends (`6–12` entries).

---

## Round 3 — Gate R1 Re-Verification Post-Wave 2 (`2026-12-15T00:33:35Z`)

- **Verdict**: **`GATE_R1_REJECT_NEEDS_WAVE3_FIXES`** (`2 / 10` surgical fixes assigned for Wave 3)
- **Wave 2 Items Verified Clean**: `R2-B01` (`repaired_r1` exact CSV `0.887/0.850/0.851` vs `0.883/0.812/0.807`, `0` `0.720`/`0.619`), `R2-B02` (`v1_31` `6.53%`/`23.9%`, `0` `"NA%"` across `40/40` pages), `R2-B03` (`v1_23` Pool 1C `1.658` vs `1.693` cal_nll & `20.5%` vs `20.8%` `test_1x`; `v1_27` `weak/collapsed gate selectivity +0.058`; `v1_37_1` `M_1M 32k` `10W/0L p=0.001953` vs non-significant `XL_10M 32k` `p=0.2500`; `stage10b` doubled-word typo fixed), and `R1-F01..R1-F09` (`0` regressions; `index`/`glossary`/`references` drawer IDs fixed).
- **Residual Gate R1 Catch (`R2-B04` underscore-separated `<code>` edge cases)**:

| Priority | Fix ID | Severity | Root Cause & Exact Wave 3 Action |
|---:|---|---|---|
| 1 | `R1-R3-F01` | `BLOCKER_UNCITED_METHODS` | `v1_23.qmd` mentions `<code>babilong_1A_S_250k</code>` / `babilong_*` without linking `kuratov2024` / `#babilong-benchmark`, and `v1_36.qmd` mentions `<code>C3_mup_live</code>` / `C3 muP` without linking `yang2022mup` / `#mup-scaling` (missed by `\b` in `tools/verify_atlas_links_and_citations.py` because `_` is `\w`). Link both in `.qmd`s and switch `_METHOD_CITATION_RULES` to `(?<![A-Za-z0-9])...(?![A-Za-z0-9])` (case-insensitive `muP`). |
| 2 | `R1-R3-F02` | `GOVERNANCE_RECEIPTS` | After Wave 3 re-render, Gate R1 Round 4 will update `repaired_r1` (`READY_FOR_R1_R2_REVERIFY`) plus `v1_23`, `v1_27`, `v1_31`, `v1_36`, `v1_37_1` in `atlas/data/reviewer_notes.json` to `GATE_R1_APPROVED_PENDING_R2`. |

---

## Round 4 — Gate R1 Final Re-Verification Post-Wave 3 (`2026-12-15T00:39:14Z`)

- **Verdict**: **`GATE_R1_APPROVED_CLEAN`** (`0 / 10` remaining defects; `R1-R3-F01` & `R1-R3-F02` verified clean alongside `R2-B01..R2-B04` and `R1-F01..R1-F09`).
- **Verified Round 4 Metrics**:
  - `40/40` pages rendered; `44/44` live external primary URLs (`0` Crossref mismatches); `2,739` internal links (`0` broken); `239` method citations (`0` unlinked in verifier AND `0` uncited in independent underscore-aware case-insensitive `<main>` scan); `0` `NA%` hits; `0` `<pre><code>&lt;` raw-HTML leaks; `0` `excluded_token_findings` (`47` honest prose exclusion notes); `0` host-path/username/worker-alias leaks.
  - `atlas/data/reviewer_notes.json` synced to `GATE_R1_APPROVED_PENDING_R2` across all `40` page entries (`repaired_r1`, `v1_23`, `v1_27`, `v1_31`, `v1_36`, `v1_37_1` updated).

---

## Round 5 — Gate R1 Delta Verification Post-Wave 4 (`2026-12-15T01:01:51Z`)

- **Verdict**: **`GATE_R1_APPROVED_CLEAN`** (`0 / 10` remaining defects; `DEF-R2-01..DEF-R2-05` verified directly on rendered `atlas/_site/` HTML/Plotly JSON and live Crossref API).
- **Verified Round 5 Delta Metrics**:
  - `56/56` live external URLs verified as true original primary works (`44 -> 56`: `wu2024longmemeval`, `petty2026statebench`, `statebench_repo`, `page1954cusum`, `cappe2009em`, `dempster1977em`, `lange1989t`, `holland1977irls`, `hoerl1970ridge`, `cover1967knn`, plus live Crossref confirmation of Elsevier DOIs `josephson1962` `10.1016/0031-9163(62)91369-0` and `yoshida1990st4` `10.1016/0375-9601(90)90092-3`).
  - `103` Plotly JSON widgets audited: `731/731` `error_y` points aligned (`0` scrambled, `30/30` spot-checked `v1_19` animated SD points exact vs CSV), `0` frame mismatches, `0` `<br>` / `IMM_Secondary` legend artifacts, `0` JSON/hover `NA`/`NA%` leaks.
  - `2,758` internal links (`0` broken), `268` method mentions (`0` unlinked), `repaired_r1.html` drawer confirmed `GATE_R1_APPROVED_PENDING_R2`.

---

## Gate R2 Clean-Room Blinded Verification & Final Sign-Off

- **Gate R2 Round 1 (`2026-12-15T00:47:38Z`)**: `REJECT_NEEDS_FIXES` (`DEF-R2-01`..`DEF-R2-05`: `284` animated `error_y` mismatches, `"NA%"`/`NA` hover leaks, uncited `StateBench`/`LongMemEval`/`CUSUM`/`Online-EM`/`Student-t IRLS`/`Ridge`/`kNN`/`Josephson ST4`, animation trace mismatches, and `<br />`/`IMM_Secondary` legend artifacts) -> resolved in **Wave 4**.
- **Gate R2 Round 2 (`2026-12-15T01:10:01Z`)**: `REJECT_NEEDS_FIXES` (`DEF-R2-06` internal IMM module glossary links across `12` pages + missing `#dualspeed-notebook`; `DEF-R2-07` stale `22`/`44` drawer & `README.md` counts) -> resolved in **Wave 5**.
- **Gate R2 Final Delta Confirmation (`2026-12-15T01:20:00Z`)**: **`APPROVED_CLEAN`** (`0` remaining defects across all `40/40` pages, `2,783` internal links, `56/56` live primary URLs, `379` method/module citation checks [`0` uncited], `26/26` glossary cards, `103` Plotly widgets [`731/731` `error_y` exact, `38/38` frame-consistent, `0` `NA%`/legend/canvas/p-zero defects], `24/24` SVGs, `13/13` scope pills, `40/40` `reviewer_notes.json` pages signed `APPROVED_CLEAN`).

---

## Model Signatures

| Role | Model Signature | Tier Rank |
|---|---|---:|
| Gate R1 & Gate R2 Reviewer | `Gemini 4 Pro` | `3` |
| Author / Builder | `Gemini 4 Flash` | `1` |
| Orchestrator | `Gemini 4 Neon` | `—` |
