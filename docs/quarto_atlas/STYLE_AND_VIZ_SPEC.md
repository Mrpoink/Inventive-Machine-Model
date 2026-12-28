# IMM Verified Scientific Atlas — Style & Visualization Specification

This specification codifies the Storytelling-with-Data visual standards, interactive R/Plotly + Crosstalk mechanics, unified system diagram rules, and research-paper UX components used across all Quarto Atlas pages.

## 1. Quarto Document & Layout Configuration

- **Theme & CSS**: `theme: flatly`, `page-layout: full`, `toc: true`, `toc-depth: 3`, paired with `atlas/styles.css` for callout cards, SVG highlight rings, and collapsible audit drawers.
- **Execution Defaults**: `execute: echo: false, warning: false, message: false`.
- **Self-Contained Data Ingestion**: All R/Python chunks read strictly from `atlas/data/*_verified.csv`, `atlas/data/v1_37_1_wilcoxon.json`, `atlas/data/v1_38_precursor_verified.json`, and `docs/quarto_atlas/verified_experiments_manifest.json` using relative paths only (zero absolute host paths or usernames).

## 2. Storytelling-with-Data Preattentive Color Palette

| Series / Role | Canonical Name | Hex Code | Visual Rationale |
|---|---|---:|---|
| Primary Test Architecture | `IMM (Persistent Memory)` (`orangered2`) | `#EE4000` | High-salience focal hue drawing immediate preattentive focus |
| Secondary IMM Variant | `IMM Variant / DualSpeed / Control` | `#E69F00` | Warm Okabe-Ito amber distinguishing secondary IMM ablations |
| Primary Same-Class Rival | `Gated DeltaNet (Linear RNN)` (`dodgerblue3`) | `#1874CD` | Calm, saturated cool contrast for primary linear-RNN comparison |
| Transformer Baseline | `Causal Transformer (RoPE)` (`grey45`) | `#737373` | Muted neutral grey receding behind focal recurrent models |
| Guessing / Empirical Floor | `Zero-Parameter Floor` (`grey20`) | `#333333` | Dark neutral reference anchor for guessing / recency floors |
| Theoretical Ceiling | `Bayes-Oracle` | `#009E73` | Okabe-Ito emerald reserved exclusively for exact causal Bayes bounds |
| Auxiliary Baselines | `Mamba2 / TTT / Qwen3 / Other` | `#CC79A7` | Muted Okabe-Ito mauve for auxiliary external rivals |
| Horizontal Gridlines | `gridcolor` (`grey92`) | `#EBEBEB` | Subtle horizontal measurement guides only |
| Axis Line | `linecolor` (`grey75`) | `#BFBFBF` | Clean bottom x-axis spine |
| Marker Outline | `marker.line.color` (`grey15`) | `#262626` | Crisp marker separation on summary & animated scatter points |

## 3. Decluttering & Encoding Rules

1. **White Canvas & Minimal Gridlines**:
   - `plot_bgcolor = "#FFFFFF"`, `paper_bgcolor = "#FFFFFF"`.
   - Zero vertical gridlines (`xaxis: showgrid = FALSE, zeroline = FALSE`).
   - Zero horizontal zerolines (`yaxis: zeroline = FALSE`), keeping only light horizontal gridlines (`gridcolor = "#EBEBEB"`).
   - Clean x-axis spine (`showline = TRUE, linecolor = "#BFBFBF"`).
2. **External Right-Side Legend**:
   - `legend = list(orientation = "v", x = 1.02, y = 1.0, yanchor = "top", font = list(size = 11))` so legends never occlude trajectories.
3. **Size / Promotion Hierarchy**:
   - Smaller tiers or unpromoted controls use dotted lines + circles (`linetype = "dot"`, `symbol = "circle"`).
   - Larger or promoted tiers use solid lines + diamonds (`linetype = "solid"`, `symbol = "diamond"`).
4. **Critical Plotly `error_y` Ordering Invariant**:
   - R Plotly assigns trace colors/grouping alphabetically by `series_id`. Summary data frames **MUST** run `arrange(series_id, x)` immediately before passing `error_y = list(type = "data", array = ~sd, ...)` so error bars align 1:1 with their parent trace.
5. **Rich Custom Hover Tooltips**:
   - Offload exact SD, IQR, calibrated NLL, Wilcoxon p-value, latency (ms), and VRAM (MiB) into `hoverinfo = "text"`, `text = ~hover_text` to keep chart axes uncluttered.

## 4. Interactive Filtering & Smooth Frame Animation

- **Linked Filter Bars (`crosstalk::bscols`)**:
  - Wrap shared tables with `crosstalk::highlight_key(df, ~row_key, group = "<page_group>")`.
  - Pair `filter_checkbox` (architecture family, model tier, regime/split) and `filter_slider` (calibrated NLL ceiling, active parameters, or lag) inside `crosstalk::bscols(...)` above linked plots.
- **Animated Context / Epoch Transitions (`plotly`)**:
  - Map `frame = ~context_split` (or `~epoch` / `~wave`) and `ids = ~series_id`.
  - Configure smooth non-redraw transitions:
    `animation_opts(frame = 750, transition = 450, easing = "cubic-in-out", redraw = FALSE)`
  - Include `animation_slider(currentvalue = list(prefix = "...", font = list(size = 12, color = "#333333")))` and Play/Pause button (`animation_button(visible = TRUE)`).

## 5. Extended Research Paper UX Components

1. **Big Idea Callout Box**:
   - Every experiment page opens with a styled callout block displaying `big_idea_type` (`Breakthrough` in `#EE4000` accent or `Falsification` in `#1874CD` / `#333333` accent), `audit_status`, and the metric-grounded `big_idea_headline`.
2. **Unified IMM System SVG Diagram**:
   - Canonical 7-subsystem pipeline diagram:
     `["input_stem", "l0_fast", "write_marshal", "kv_booths", "j2_lie_core", "cuda_engine", "readout_head"]`.
   - **Component/Ablation Pages (`category == "component_test"`)**: Render the unified SVG with `highlight_subsystems` accented in `#EE4000` (glowing border + pointer callout) and inactive subsystems muted in `#737373`.
   - **Full-Model Benchmark Pages (`category == "full_model_benchmark"`)**: Omit the subsystem spotlight diagram (`highlight_subsystems == []`) so full-model benchmarks focus cleanly on end-to-end trajectories and statistical tables.
3. **Glossary Links with Domain Metaphors (`glossary.html#<id>`)**:
   - Technical mechanisms link inline to `glossary.html#<id>` explanations anchored by concrete metaphors:
     - `fire-marshal-backpressure`: *Fire-Marshal Door Clicker* (occupancy saturation and door repulsion `kappa_marshal`, `C_marshal`).
     - `vip-shielding`: *VIP Guest Shielding* (protecting high-salience fact slots via `gamma_vip`, `eta_vip`).
     - `standing-room-bar-sink`: *Standing-Room 9th Bar Sink* (absorptive distractor sink `b_bar` preventing booth pollution).
     - `josephson-snap`: *Discrete Josephson ST4 Snap* (quantized phase-locking of recurrent state transitions).
     - `lie-rotation-compass`: *Lie-Group Rotation Compass* (norm-preserving `SO(n)` / SPD8 associative transport).
     - `dualspeed-notebook`: *Dual-Speed Fast/Slow Notebook* (`L0_fast` transient buffer feeding `L1_slow` persistent booths).
4. **Collapsible Reviewer Audit Drawer & Model Signatures Footer**:
   - Every page ends with a collapsed `<details>` audit drawer (`<summary>Reviewer Audit Drawer & Verification Receipts</summary>`) listing `csv_stages`, `csv_row_counts`, `source_artifacts`, `builds_upon` / `superseded_by` lineage, and anti-leak / honesty invariants (`public_beat_claim = false`, `is_general_model = false`).
   - Standardized Model Signatures Footer:
     - **Author / Builder Model**: `Gemini 4 Flash`
     - **Orchestrator Model**: `Gemini 4 Neon`
     - **Gate R1/R2 Reviewer Model**: `Gemini 4 Pro`
