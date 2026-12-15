suppressPackageStartupMessages({
  library(tidyverse)
  library(plotly)
  library(crosstalk)
  library(jsonlite)
  library(htmltools)
  library(scales)
})

# ==============================================================================
# Canonical Storytelling-with-Data Palette
# ==============================================================================
IMM_PALETTE <- list(
  IMM = "#EE4000",
  IMM_Secondary = "#E69F00",
  GatedDeltaNet = "#1874CD",
  CausalTF = "#737373",
  ZeroParam = "#333333",
  BayesOracle = "#009E73",
  Other = "#CC79A7",
  Grid = "#EBEBEB",
  AxisLine = "#BFBFBF",
  MarkerOutline = "#262626"
)

IMM_FAMILY_COLORS <- c(
  "IMM" = IMM_PALETTE$IMM,
  "IMM_Secondary" = IMM_PALETTE$IMM_Secondary,
  "GatedDeltaNet" = IMM_PALETTE$GatedDeltaNet,
  "CausalTF" = IMM_PALETTE$CausalTF,
  "ZeroParam" = IMM_PALETTE$ZeroParam,
  "BayesOracle" = IMM_PALETTE$BayesOracle,
  "Other" = IMM_PALETTE$Other
)

.atlas_cache <- new.env(parent = emptyenv())

resolve_atlas_data_dir <- function(data_dir = NULL) {
  if (!is.null(data_dir) && dir.exists(data_dir)) {
    return(normalizePath(data_dir, winslash = "/", mustWork = FALSE))
  }
  candidates <- c("data", "../data", "atlas/data")
  for (cand in candidates) {
    if (file.exists(file.path(cand, "imm_summary_metrics_verified.csv"))) {
      return(cand)
    }
  }
  stop("Could not locate verified atlas data directory (checked data/, ../data/, atlas/data/).")
}

resolve_rel_prefix <- function(data_dir = NULL) {
  d <- if (is.null(data_dir)) resolve_atlas_data_dir() else data_dir
  if (grepl("^\\.\\./", d) || basename(getwd()) == "experiments") {
    return("../")
  }
  ""
}

get_canonical_citations <- function(data_dir = NULL) {
  d <- resolve_atlas_data_dir(data_dir)
  cpath <- file.path(d, "canonical_citations.json")
  if (!exists("citations", envir = .atlas_cache)) {
    raw <- jsonlite::fromJSON(cpath, simplifyVector = FALSE)
    assign("citations", raw$citations, envir = .atlas_cache)
  }
  get("citations", envir = .atlas_cache)
}

get_verified_manifest <- function(data_dir = NULL) {
  d <- resolve_atlas_data_dir(data_dir)
  candidates <- c(
    file.path(d, "verified_experiments_manifest.json"),
    file.path("..", "docs", "quarto_atlas", "verified_experiments_manifest.json"),
    file.path("..", "..", "docs", "quarto_atlas", "verified_experiments_manifest.json"),
    file.path("docs", "quarto_atlas", "verified_experiments_manifest.json")
  )
  mpath <- candidates[file.exists(candidates)][1]
  if (is.na(mpath)) {
    stop("Could not locate verified_experiments_manifest.json.")
  }
  man <- jsonlite::fromJSON(mpath, simplifyVector = FALSE)
  assign("manifest", man, envir = .atlas_cache)
  man
}

load_atlas_data <- function(data_dir = NULL) {
  d <- resolve_atlas_data_dir(data_dir)
  rel_prefix <- resolve_rel_prefix(d)

  summary_df <- readr::read_csv(
    file.path(d, "imm_summary_metrics_verified.csv"),
    show_col_types = FALSE
  )
  seeds_df <- readr::read_csv(
    file.path(d, "imm_seed_runs_verified.csv"),
    show_col_types = FALSE
  )
  kernel_df <- readr::read_csv(
    file.path(d, "imm_kernel_telemetry_verified.csv"),
    show_col_types = FALSE
  )
  dynamics_df <- readr::read_csv(
    file.path(d, "imm_training_dynamics_verified.csv"),
    show_col_types = FALSE
  )
  forensics_df <- readr::read_csv(
    file.path(d, "imm_failure_forensics_verified.csv"),
    show_col_types = FALSE
  )

  wilcoxon <- jsonlite::fromJSON(file.path(d, "v1_37_1_wilcoxon.json"), simplifyVector = FALSE)
  v138 <- jsonlite::fromJSON(file.path(d, "v1_38_precursor_verified.json"), simplifyVector = FALSE)
  citations <- get_canonical_citations(d)
  manifest <- get_verified_manifest(d)

  exp_tbl <- purrr::map_dfr(manifest$experiments, function(e) {
    rc <- unlist(e$csv_row_counts)
    total_csv <- if (length(rc) > 0) sum(as.integer(rc)) else 0L
    tibble::tibble(
      exp_id = e$exp_id,
      slug = e$slug,
      version_label = e$version_label,
      title = e$title,
      era = e$era,
      era_label = e$era_label,
      category = e$category,
      big_idea_type = e$big_idea_type,
      big_idea_headline = e$big_idea_headline,
      audit_status = e$audit_status,
      raw_audit_status = e$raw_audit_status %||% e$audit_status,
      outcome_rating = e$outcome_rating %||% "Negative",
      gates_passed = as.integer(e$gates_passed %||% 0L),
      gates_total = as.integer(e$gates_total %||% 1L),
      gate_pass_pct = as.numeric(e$gate_pass_pct %||% 0.0),
      gate_basis = e$gate_basis %||% "",
      total_csv_rows = total_csv,
      summary_rows = as.integer(e$csv_row_counts$imm_summary_metrics_verified.csv %||% 0L),
      seed_rows = as.integer(e$csv_row_counts$imm_seed_runs_verified.csv %||% 0L),
      kernel_rows = as.integer(e$csv_row_counts$imm_kernel_telemetry_verified.csv %||% 0L),
      dynamics_rows = as.integer(e$csv_row_counts$imm_training_dynamics_verified.csv %||% 0L),
      forensics_rows = as.integer(e$csv_row_counts$imm_failure_forensics_verified.csv %||% 0L)
    )
  })

  list(
    data_dir = d,
    rel_prefix = rel_prefix,
    summary = summary_df,
    seeds = seeds_df,
    kernel = kernel_df,
    dynamics = dynamics_df,
    forensics = forensics_df,
    wilcoxon = wilcoxon,
    v138 = v138,
    citations = citations,
    manifest = manifest,
    experiments_df = exp_tbl
  )
}

`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a

# ==============================================================================
# Architecture Family Color Classifier
# ==============================================================================
classify_model_role <- function(architecture_family, model_variant = "") {
  fam <- tolower(as.character(architecture_family %||% ""))
  var <- tolower(as.character(model_variant %||% ""))
  dplyr::case_when(
    stringr::str_detect(fam, "bayes|oracle") | stringr::str_detect(var, "bayes|oracle") ~ "BayesOracle",
    stringr::str_detect(fam, "zero|0p|heuristic|empirical|floor") | stringr::str_detect(var, "^0p-|lastmention|empirical") ~ "ZeroParam",
    stringr::str_detect(fam, "deltanet|gdn") | stringr::str_detect(var, "gateddeltanet|gdn") ~ "GatedDeltaNet",
    stringr::str_detect(fam, "transformer|causaltf") | stringr::str_detect(var, "causaltf|rope") ~ "CausalTF",
    stringr::str_detect(var, "dualspeed|control|eager|unfused|j0|j1|j3") & stringr::str_detect(fam, "imm") ~ "IMM_Secondary",
    stringr::str_detect(fam, "imm|lie|cabinet|riccati|rls|multop|slot") ~ "IMM",
    TRUE ~ "Other"
  )
}

# ==============================================================================
# Decluttered Plotly Layout & Error-Bar / Animation Helpers
# ==============================================================================
apply_imm_layout <- function(p, title = NULL, subtitle = NULL, xlab = "", ylab = "",
                             y_range = NULL, show_legend = TRUE, margin_r = 160) {
  title_obj <- if (!is.null(title) && nzchar(title)) {
    txt <- if (!is.null(subtitle) && nzchar(subtitle)) {
      paste0("<b>", title, "</b><br><span style='font-size:12px;color:#555555;'>", subtitle, "</span>")
    } else {
      paste0("<b>", title, "</b>")
    }
    list(text = txt, x = 0.01, xanchor = "left", font = list(size = 15, color = "#1F2933"))
  } else {
    NULL
  }

  yaxis_cfg <- list(
    title = list(text = ylab, font = list(size = 12, color = "#333333")),
    showgrid = TRUE,
    gridcolor = IMM_PALETTE$Grid,
    zeroline = FALSE,
    showline = FALSE,
    tickfont = list(size = 11, color = "#444444")
  )
  if (!is.null(y_range)) {
    yaxis_cfg$range <- y_range
  }

  p %>%
    plotly::layout(
      title = title_obj,
      plot_bgcolor = "#FFFFFF",
      paper_bgcolor = "#FFFFFF",
      font = list(family = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", color = "#222222"),
      xaxis = list(
        title = list(text = xlab, font = list(size = 12, color = "#333333")),
        showgrid = FALSE,
        zeroline = FALSE,
        showline = TRUE,
        linecolor = IMM_PALETTE$AxisLine,
        tickfont = list(size = 11, color = "#444444")
      ),
      yaxis = yaxis_cfg,
      showlegend = show_legend,
      legend = list(
        orientation = "v",
        x = 1.02,
        y = 1.0,
        yanchor = "top",
        font = list(size = 11, color = "#333333"),
        bgcolor = "rgba(255,255,255,0.85)"
      ),
      margin = list(t = if (!is.null(title)) 68 else 24, r = margin_r, b = 55, l = 62),
      hoverlabel = list(bgcolor = "#FFFFFF", bordercolor = "#CCCCCC", font = list(size = 12, color = "#111111"))
    ) %>%
    plotly::config(displayModeBar = TRUE, displaylogo = FALSE)
}

prep_error_bar_df <- function(df, series_col = "series_id", x_col = "x") {
  df %>% dplyr::arrange(.data[[series_col]], .data[[x_col]])
}

apply_imm_animation <- function(p, prefix = "Stage: ") {
  p %>%
    plotly::animation_opts(frame = 750, transition = 450, easing = "cubic-in-out", redraw = FALSE) %>%
    plotly::animation_slider(currentvalue = list(prefix = prefix, font = list(size = 12, color = "#333333"))) %>%
    plotly::animation_button(visible = TRUE)
}

strip_html_indent <- function(x) {
  s <- as.character(x)
  gsub("(?m)^[ \t]+", "", s, perl = TRUE)
}

as_pandoc_raw_html <- function(x) {
  s <- strip_html_indent(x)
  if (grepl("^\\s*```\\{=html\\}", s)) {
    return(htmltools::HTML(s))
  }
  htmltools::HTML(paste0("\n```{=html}\n", s, "\n```\n"))
}

emit_raw_html <- function(x) {
  cat(as.character(as_pandoc_raw_html(x)))
}

format_p_val <- function(p) {
  if (is.na(p)) return("NA")
  if (p < 2.2e-16) return("< 2.2e-16")
  sprintf("%.2e", p)
}

format_p_clause <- function(p) {
  if (is.na(p)) return("p = NA")
  if (p < 2.2e-16) return("p < 2.2e-16")
  sprintf("p = %.2e", p)
}

humanize_legend_label <- function(nm) {
  s <- as.character(nm %||% "")
  s <- gsub("\\bIMM_Secondary\\b", "IMM (Secondary Variant)", s)
  s
}

dedupe_plotly_legend <- function(p, strip_br = TRUE, keep_after_br = FALSE) {
  pb <- plotly::plotly_build(p)
  clean_name <- function(nm) {
    nm <- as.character(nm %||% "")
    if (keep_after_br && grepl("<br\\s*/?>", nm)) {
      nm <- sub("^.*<br\\s*/?>", "", nm)
    } else if (strip_br && grepl("<br\\s*/?>", nm)) {
      nm <- sub("<br\\s*/?>.*$", "", nm)
    }
    humanize_legend_label(nm)
  }

  seen <- character(0)
  for (i in seq_along(pb$x$data)) {
    nm <- clean_name(pb$x$data[[i]]$name)
    pb$x$data[[i]]$name <- nm
    if (nzchar(nm)) {
      pb$x$data[[i]]$legendgroup <- nm
      if (nm %in% seen) {
        pb$x$data[[i]]$showlegend <- FALSE
      } else {
        seen <- c(seen, nm)
        pb$x$data[[i]]$showlegend <- TRUE
      }
    }
  }
  if (!is.null(pb$x$frames) && length(pb$x$frames) > 0) {
    for (fi in seq_along(pb$x$frames)) {
      for (ti in seq_along(pb$x$frames[[fi]]$data)) {
        if (!is.null(pb$x$frames[[fi]]$data[[ti]]$name)) {
          nm_f <- clean_name(pb$x$frames[[fi]]$data[[ti]]$name)
          pb$x$frames[[fi]]$data[[ti]]$name <- nm_f
          pb$x$frames[[fi]]$data[[ti]]$legendgroup <- nm_f
        }
      }
    }
  }
  pb
}

fmt_na_pct <- function(x, digits = 1, na_label = "Not logged") {
  ifelse(is.na(x), na_label, sprintf(paste0("%.", digits, "f%%"), 100 * x))
}

fmt_na_num <- function(x, digits = 2, na_label = "Not logged") {
  ifelse(is.na(x), na_label, sprintf(paste0("%.", digits, "f"), x))
}

build_clean_animated_scatter <- function(df,
                                         x_col,
                                         y_col,
                                         frame_col,
                                         series_col,
                                         color_col = series_col,
                                         colors_map = IMM_FAMILY_COLORS,
                                         sd_col = NULL,
                                         text_col = "hover_txt",
                                         mode = "lines+markers",
                                         marker_size = 8,
                                         line_width = 2.4,
                                         prefix = "Stage: ",
                                         frame_ms = 750,
                                         transition_ms = 450,
                                         title = NULL,
                                         subtitle = NULL,
                                         xlab = "",
                                         ylab = "",
                                         y_range = NULL,
                                         xaxis_extra = NULL,
                                         yaxis_extra = NULL,
                                         shapes = NULL,
                                         margin_r = 160) {
  frame_vals <- df[[frame_col]]
  frame_levels <- if (is.factor(frame_vals)) levels(frame_vals) else as.character(unique(frame_vals))

  series_vals <- df[[series_col]]
  series_levels <- if (is.factor(series_vals)) levels(series_vals) else sort(as.character(unique(series_vals)))

  # Map each series to a deterministic hex color
  ser_color_tbl <- df %>%
    dplyr::distinct(.data[[series_col]], .data[[color_col]]) %>%
    dplyr::mutate(
      s_chr = as.character(.data[[series_col]]),
      c_chr = as.character(.data[[color_col]])
    )

  get_series_hex <- function(s) {
    ck <- ser_color_tbl$c_chr[ser_color_tbl$s_chr == s][1]
    if (!is.na(ck) && ck %in% names(colors_map)) {
      return(unname(colors_map[[ck]]))
    }
    if (s %in% names(colors_map)) {
      return(unname(colors_map[[s]]))
    }
    IMM_PALETTE$Other
  }

  as_json_arr <- function(v, is_num = TRUE) {
    if (length(v) == 0) {
      return(if (is_num) numeric(0) else character(0))
    }
    I(v)
  }

  first_fr <- frame_levels[1]
  p <- plotly::plot_ly()
  for (s in series_levels) {
    sub <- df %>%
      dplyr::filter(as.character(.data[[frame_col]]) == first_fr, as.character(.data[[series_col]]) == s) %>%
      dplyr::arrange(.data[[x_col]])
    col_hex <- get_series_hex(s)
    disp_name <- humanize_legend_label(s)

    trace_args <- list(
      p = p,
      x = as_json_arr(sub[[x_col]], TRUE),
      y = as_json_arr(sub[[y_col]], TRUE),
      text = if (!is.null(text_col) && text_col %in% names(sub)) as_json_arr(as.character(sub[[text_col]]), FALSE) else character(0),
      type = "scatter",
      mode = mode,
      name = disp_name,
      legendgroup = disp_name,
      showlegend = TRUE,
      marker = list(
        size = marker_size,
        color = col_hex,
        line = list(color = IMM_PALETTE$MarkerOutline, width = 1)
      ),
      hoverinfo = "text"
    )
    if (grepl("lines", mode)) {
      trace_args$line <- list(width = line_width, color = col_hex)
    }
    if (!is.null(sd_col) && sd_col %in% names(sub)) {
      trace_args$error_y <- list(
        type = "data",
        array = as_json_arr(as.numeric(sub[[sd_col]]), TRUE),
        visible = TRUE,
        thickness = 1.3,
        width = 4,
        color = col_hex
      )
    }
    p <- do.call(plotly::add_trace, trace_args)
  }

  p <- p %>%
    apply_imm_layout(
      title = title,
      subtitle = subtitle,
      xlab = xlab,
      ylab = ylab,
      y_range = y_range,
      show_legend = TRUE,
      margin_r = margin_r
    )

  if (!is.null(xaxis_extra) || !is.null(yaxis_extra) || !is.null(shapes)) {
    l_args <- list(p = p)
    if (!is.null(xaxis_extra)) l_args$xaxis <- xaxis_extra
    if (!is.null(yaxis_extra)) l_args$yaxis <- yaxis_extra
    if (!is.null(shapes)) l_args$shapes <- shapes
    p <- do.call(plotly::layout, l_args)
  }

  pb <- plotly::plotly_build(p)

  # Ensure bottom margin accommodates the animation slider cleanly
  pb$x$layout$margin$b <- max(pb$x$layout$margin$b %||% 55, 88)

  # Pack identically ordered traces & exact per-(frame, trace, x) error_y arrays across all frames
  pb$x$frames <- lapply(frame_levels, function(fr) {
    fdata <- lapply(seq_along(series_levels), function(ti) {
      s <- series_levels[ti]
      disp_name <- humanize_legend_label(s)
      sub <- df %>%
        dplyr::filter(as.character(.data[[frame_col]]) == fr, as.character(.data[[series_col]]) == s) %>%
        dplyr::arrange(.data[[x_col]])
      tr_out <- list(
        name = disp_name,
        x = as_json_arr(sub[[x_col]], TRUE),
        y = as_json_arr(sub[[y_col]], TRUE),
        text = if (!is.null(text_col) && text_col %in% names(sub)) as_json_arr(as.character(sub[[text_col]]), FALSE) else character(0)
      )
      if (!is.null(sd_col) && sd_col %in% names(sub)) {
        tr_out$error_y <- list(
          type = "data",
          array = as_json_arr(as.numeric(sub[[sd_col]]), TRUE),
          visible = TRUE,
          thickness = 1.3,
          width = 4,
          color = get_series_hex(s)
        )
      }
      tr_out
    })
    list(name = fr, data = fdata, traces = I(seq_along(series_levels) - 1L))
  })

  anim_opts <- list(
    fromcurrent = TRUE,
    mode = "immediate",
    transition = list(duration = transition_ms, easing = "cubic-in-out"),
    frame = list(duration = frame_ms, redraw = FALSE)
  )

  pb$x$layout$updatemenus <- list(list(
    type = "buttons",
    direction = "right",
    showactive = FALSE,
    y = 0,
    x = 0,
    yanchor = "top",
    xanchor = "right",
    pad = list(t = 60, r = 5),
    buttons = list(list(
      label = "Play",
      method = "animate",
      args = list(NULL, anim_opts)
    )),
    visible = TRUE
  ))

  pb$x$layout$sliders <- list(list(
    currentvalue = list(
      prefix = prefix,
      xanchor = "right",
      font = list(size = 12, color = "#333333")
    ),
    steps = lapply(frame_levels, function(fr) {
      list(
        method = "animate",
        args = list(list(fr), list(
          transition = list(duration = transition_ms, easing = "cubic-in-out"),
          frame = list(duration = frame_ms, redraw = FALSE),
          mode = "immediate"
        )),
        label = fr,
        value = fr
      )
    }),
    visible = TRUE,
    pad = list(t = 40)
  ))

  pb
}

prepare_normalized_forensics <- function(for_exp, use_variant_x = FALSE) {
  for_exp %>%
    dplyr::filter(!is.na(metric_name), !is.na(gate_threshold), gate_threshold > 0) %>%
    dplyr::mutate(
      gate_label = dplyr::if_else(gate_passed, "PASS", "FAIL"),
      is_upper_cap = probe_id %in% c("1A", "1B", "2", "3", "C3_mup_live") |
        metric_name %in% c("dead_slots_frac", "corpus_dead_slots_frac", "mean_a_distractor"),
      gate_rule = dplyr::if_else(is_upper_cap, "Cap (<= threshold)", "Floor (>= threshold)"),
      unit_label = dplyr::case_when(
        metric_name == "l4m_32k_b1_ms_per_query" ~ "ms / query",
        stringr::str_ends(metric_name, "_pct") ~ "% spread",
        metric_name %in% c("leak_max_drift", "lam_T_max_fwd_diff", "lamt_rel") ~ "max abs / rel diff",
        TRUE ~ "accuracy / fraction"
      ),
      norm_ratio = metric_value / gate_threshold,
      x_label = if (use_variant_x) paste(probe_id, model_variant, sep = " · ") else probe_id,
      row_key = paste(probe_id, regime, model_variant, sep = "::"),
      hover_txt = sprintf(
        "<b>Probe %s</b> (%s)<br>Metric: <code>%s</code> (%s)<br>Measured: <b>%.4g</b> vs Gate: <b>%.4g</b> (%s)<br>Normalized Ratio: <b>%.3fx</b> of threshold<br>Verdict: <b>%s</b>",
        probe_id, model_variant, metric_name, unit_label,
        metric_value, gate_threshold, gate_rule, norm_ratio, gate_label
      )
    )
}

plot_normalized_forensics <- function(sd_f, title, subtitle = NULL, xlab = "Stage-0 Probe",
                                      tickangle = 0) {
  plotly::plot_ly(
    data = sd_f,
    x = ~x_label,
    y = ~norm_ratio,
    color = ~gate_label,
    colors = c("PASS" = IMM_PALETTE$BayesOracle, "FAIL" = IMM_PALETTE$IMM),
    type = "bar",
    text = ~hover_txt,
    hoverinfo = "text"
  ) %>%
    apply_imm_layout(
      title = title,
      subtitle = subtitle %||% "Normalized to each probe's Stage-0 gate threshold (1.0 = exact pass/fail boundary; native units in table below)",
      xlab = xlab,
      ylab = "Ratio to Gate Threshold (1.0 = Boundary)"
    ) %>%
    plotly::layout(
      xaxis = list(tickangle = tickangle),
      shapes = list(list(
        type = "line", x0 = 0, x1 = 1, xref = "paper", y0 = 1.0, y1 = 1.0,
        line = list(color = IMM_PALETTE$ZeroParam, width = 1.4, dash = "dash")
      ))
    )
}

emit_forensics_table <- function(for_tbl, group_name, table_id) {
  tbl_rows <- purrr::pmap(for_tbl, function(probe_id, model_variant, metric_name, unit_label,
                                            metric_value, gate_threshold, gate_rule,
                                            norm_ratio, gate_label, row_key, ...) {
    badge_cls <- if (gate_label == "PASS") "audit-pill audit-pill-pass" else "audit-pill audit-pill-fail"
    htmltools::tags$tr(
      `data-key` = row_key,
      htmltools::tags$td(htmltools::tags$strong(probe_id)),
      htmltools::tags$td(htmltools::tags$code(model_variant)),
      htmltools::tags$td(htmltools::tags$code(metric_name)),
      htmltools::tags$td(unit_label),
      htmltools::tags$td(sprintf("%.4g", metric_value)),
      htmltools::tags$td(sprintf("%s (%.4g)", gate_rule, gate_threshold)),
      htmltools::tags$td(sprintf("%.3fx", norm_ratio)),
      htmltools::tags$td(htmltools::span(class = badge_cls, gate_label))
    )
  })

  emit_raw_html(
    htmltools::tagList(
      htmltools::div(
        class = "atlas-table-wrap",
        htmltools::tags$table(
          id = table_id,
          class = "atlas-table",
          htmltools::tags$thead(
            htmltools::tags$tr(
              htmltools::tags$th("Probe"),
              htmltools::tags$th("Variant"),
              htmltools::tags$th("Metric"),
              htmltools::tags$th("Native Unit"),
              htmltools::tags$th("Measured Value"),
              htmltools::tags$th("Gate Rule & Threshold"),
              htmltools::tags$th("Normalized Ratio"),
              htmltools::tags$th("Gate Verdict")
            )
          ),
          htmltools::tags$tbody(tbl_rows)
        )
      ),
      htmltools::tags$script(htmltools::HTML(sprintf(
        'document.addEventListener("DOMContentLoaded", function(){ if(window.crosstalk){ var fh=new crosstalk.FilterHandle("%s"); var tbl=document.getElementById("%s"); if(tbl){ fh.on("change", function(e){ var allowed=e.value?new Set(e.value):null; tbl.querySelectorAll("tbody tr").forEach(function(tr){ tr.style.display=(!allowed||allowed.has(tr.getAttribute("data-key")))?"":"none"; }); }); } } });',
        group_name, table_id
      )))
    )
  )
}

# ==============================================================================
# Citations, Glossary Links & Reviewer Notes
# ==============================================================================
cite_work <- function(key, label = NULL, data_dir = NULL) {
  cits <- get_canonical_citations(data_dir)
  if (!(key %in% names(cits))) {
    stop(sprintf("Citation key '%s' not found in canonical_citations.json", key))
  }
  entry <- cits[[key]]
  txt <- if (is.null(label)) entry$short_label else label
  tip <- sprintf("%s (%s) — %s", entry$title, entry$venue, entry$authors)
  htmltools::tags$a(
    class = "cite-ref",
    href = entry$url,
    target = "_blank",
    rel = "noopener noreferrer",
    title = tip,
    txt
  )
}

glossary_link <- function(term_id, label, rel_prefix = NULL) {
  if (is.null(rel_prefix)) {
    rel_prefix <- resolve_rel_prefix()
  }
  htmltools::tags$a(
    class = "glossary-ref",
    href = paste0(rel_prefix, "glossary.html#", term_id),
    label
  )
}

get_reviewer_notes <- function(data_dir = NULL) {
  d <- resolve_atlas_data_dir(data_dir)
  npath <- file.path(d, "reviewer_notes.json")
  if (!file.exists(npath)) {
    return(NULL)
  }
  if (!exists("reviewer_notes", envir = .atlas_cache)) {
    raw <- jsonlite::fromJSON(npath, simplifyVector = FALSE)
    assign("reviewer_notes", raw, envir = .atlas_cache)
  }
  get("reviewer_notes", envir = .atlas_cache)
}

# ==============================================================================
# Outcome Rating Badges & Rubric Helpers
# ==============================================================================
outcome_badge_class <- function(rating) {
  r <- tolower(as.character(rating %||% "negative"))
  dplyr::case_when(
    r == "pass" ~ "outcome-badge badge-pass",
    r == "positive" ~ "outcome-badge badge-positive",
    r == "negative" ~ "outcome-badge badge-negative",
    TRUE ~ "outcome-badge badge-fail"
  )
}

render_outcome_badge <- function(exp_row, compact = FALSE) {
  if (is.data.frame(exp_row)) {
    rating <- as.character(exp_row$outcome_rating[1])
    gp <- as.integer(exp_row$gates_passed[1])
    gt <- as.integer(exp_row$gates_total[1])
    pct <- as.numeric(exp_row$gate_pass_pct[1])
    basis <- as.character(exp_row$gate_basis[1] %||% "")
    raw_st <- as.character(exp_row$raw_audit_status[1] %||% exp_row$audit_status[1] %||% "")
  } else {
    rating <- as.character(exp_row$outcome_rating %||% "Negative")
    gp <- as.integer(exp_row$gates_passed %||% 0L)
    gt <- as.integer(exp_row$gates_total %||% 1L)
    pct <- as.numeric(exp_row$gate_pass_pct %||% 0.0)
    basis <- as.character(exp_row$gate_basis %||% "")
    raw_st <- as.character(exp_row$raw_audit_status %||% exp_row$audit_status %||% "")
  }

  lbl <- if (isTRUE(compact)) {
    sprintf("%s · %.1f%% (%d/%d)", rating, pct, gp, gt)
  } else {
    sprintf("%s (%d/%d gates · %.1f%%)", rating, gp, gt, pct)
  }
  tip <- sprintf("Gate Basis: %s | Historical Raw Status: %s", basis, raw_st)
  htmltools::span(class = outcome_badge_class(rating), title = tip, lbl)
}

render_outcome_rubric_note <- function(rel_prefix = NULL) {
  if (is.null(rel_prefix)) {
    rel_prefix <- resolve_rel_prefix()
  }
  htmltools::div(
    class = "rubric-note",
    htmltools::div(
      htmltools::tags$strong("4-Tier Verified Outcome Rating Scale "),
      "(", htmltools::tags$a(href = paste0(rel_prefix, "glossary.html#outcome-rating-rubric"), "Rubric & Flight-Test Analogy →"), "):"
    ),
    htmltools::div(
      class = "rubric-note-grid",
      htmltools::span(htmltools::span(class = "outcome-badge badge-pass", "Pass · 100%"), " All pre-registered verification gates passed."),
      htmltools::span(htmltools::span(class = "outcome-badge badge-positive", "Positive · >60% & <100%"), " Verified gains carried forward; partial gate set."),
      htmltools::span(htmltools::span(class = "outcome-badge badge-negative", "Negative · >0% & ≤60%"), " Informative diagnostic control / partial falsification (exact 60% included here)."),
      htmltools::span(htmltools::span(class = "outcome-badge badge-fail", "Fail · 0%"), " Zero hypothesis gates passed (clean refutation).")
    ),
    htmltools::div(
      class = "rubric-note-footer",
      htmltools::tags$strong("Audit Integrity Note: "),
      "Every experiment in this Atlas passed independent audit integrity checks (",
      htmltools::tags$code("0"), " leaks, reproducible deterministic seeds), so ",
      htmltools::tags$code("Negative"), " / ", htmltools::tags$code("Fail"),
      " reflects the tested hypothesis, not broken science. Historical ",
      htmltools::tags$code("raw_audit_status"), " labels are preserved alongside gate ratios."
    )
  )
}

# ==============================================================================
# Extended Paper UX Components
# ==============================================================================
render_big_idea <- function(type, headline, body_html, audit_status = NULL, exp_row = NULL, rel_prefix = NULL) {
  if (is.null(rel_prefix)) {
    rel_prefix <- resolve_rel_prefix()
  }
  if (is.null(exp_row) && exists("manifest", envir = .atlas_cache)) {
    man <- get("manifest", envir = .atlas_cache)
    matched <- purrr::keep(man$experiments, ~ identical(.x$big_idea_headline, headline))
    if (length(matched) >= 1) {
      exp_row <- matched[[1]]
    }
  }

  is_bt <- tolower(type) == "breakthrough"
  box_cls <- if (is_bt) "big-idea-callout big-idea-breakthrough" else "big-idea-callout big-idea-falsification"
  badge_cls <- if (is_bt) "big-idea-badge badge-breakthrough" else "big-idea-badge badge-falsification"
  badge_txt <- if (is_bt) "Verified Breakthrough" else "Verified Falsification / Reduction"

  status_cls <- if (!is.null(audit_status) && grepl("PASS|VERIFIED|APPROVED", audit_status, ignore.case = TRUE)) {
    "audit-pill audit-pill-pass"
  } else {
    "audit-pill audit-pill-fail"
  }

  header_items <- if (!is.null(exp_row)) {
    raw_st <- exp_row$raw_audit_status %||% audit_status %||% exp_row$audit_status
    list(
      htmltools::span(class = badge_cls, badge_txt),
      render_outcome_badge(exp_row),
      if (!is.null(raw_st)) htmltools::span(class = "raw-status-pill", title = "Preserved historical audit label", paste("Raw Status:", raw_st))
    )
  } else {
    list(
      htmltools::span(class = badge_cls, badge_txt),
      if (!is.null(audit_status)) htmltools::span(class = status_cls, paste("Audit:", audit_status))
    )
  }

  rubric_footer <- if (!is.null(exp_row)) {
    htmltools::div(
      class = "big-idea-rubric-line",
      htmltools::tags$a(href = paste0(rel_prefix, "glossary.html#outcome-rating-rubric"), "Outcome Rating Rubric"),
      ": ", htmltools::tags$strong("Pass"), " (100%) · ",
      htmltools::tags$strong("Positive"), " (>60% & <100%) · ",
      htmltools::tags$strong("Negative"), " (>0% & ≤60%) · ",
      htmltools::tags$strong("Fail"), " (0%) — all Atlas campaigns passed independent integrity audits (0 leaks, deterministic seeds)."
    )
  } else {
    NULL
  }

  as_pandoc_raw_html(
    htmltools::div(
      class = box_cls,
      htmltools::div(
        class = "big-idea-header",
        header_items
      ),
      htmltools::div(class = "big-idea-headline", headline),
      htmltools::div(class = "big-idea-body", htmltools::HTML(body_html)),
      rubric_footer
    )
  )
}

render_lineage_bar <- function(exp_id, manifest, rel_prefix = NULL) {
  if (is.null(rel_prefix)) {
    rel_prefix <- resolve_rel_prefix()
  }
  exp_map <- purrr::set_names(manifest$experiments, purrr::map_chr(manifest$experiments, "exp_id"))
  cur <- exp_map[[exp_id]]
  if (is.null(cur)) {
    stop(sprintf("exp_id '%s' not found in manifest", exp_id))
  }

  mk_pill <- function(eid) {
    target <- exp_map[[eid]]
    lbl <- if (!is.null(target)) paste0(target$version_label, " (", eid, ")") else eid
    htmltools::tags$a(
      class = "lineage-pill",
      href = paste0(rel_prefix, "experiments/", eid, ".html"),
      lbl
    )
  }

  builds <- cur$builds_upon %||% list()
  sup <- cur$superseded_by

  as_pandoc_raw_html(
    htmltools::div(
      class = "lineage-bar",
      htmltools::div(
        class = "lineage-group",
        htmltools::span(class = "lineage-label", "Builds Upon:"),
        if (length(builds) == 0) {
          htmltools::span(class = "text-muted", "Origin Baseline (Repaired R1)")
        } else {
          lapply(builds, mk_pill)
        }
      ),
      htmltools::div(
        class = "lineage-group",
        htmltools::span(class = "lineage-label", "Superseded By:"),
        if (is.null(sup) || !nzchar(sup)) {
          htmltools::span(class = "text-muted", "Frontier Precursor (Latest Verified)")
        } else {
          mk_pill(sup)
        }
      )
    )
  )
}

render_imm_system_diagram <- function(highlight_nodes = character(0),
                                      focus_caption = "",
                                      is_full_model = FALSE,
                                      rel_prefix = NULL) {
  if (is.null(rel_prefix)) {
    rel_prefix <- resolve_rel_prefix()
  }
  if (isTRUE(is_full_model)) {
    return(as_pandoc_raw_html(
      htmltools::div(
        class = "imm-scope-pill",
        htmltools::tags$span(style = "color:#1874CD;", "●"),
        "Scope: Full-Model End-to-End Benchmark (subsystem spotlight omitted so end-to-end trajectories remain primary)"
      )
    ))
  }

  nodes <- list(
    list(id = "input_stem", x = 18, y = 58, w = 122, h = 64, title = "Input Stem", sub = "Embed / DFT-64 / Norms", gloss = "dft64-spectrum"),
    list(id = "l0_fast", x = 162, y = 58, w = 122, h = 64, title = "L0 Fast Buffer", sub = "Tau=48 Fade / Rotary", gloss = "rotary-monoid"),
    list(id = "write_marshal", x = 306, y = 58, w = 128, h = 64, title = "Write Marshal", sub = "Clicker / VIP / Bar Sink", gloss = "fire-marshal-clicker"),
    list(id = "kv_booths", x = 456, y = 58, w = 122, h = 64, title = "KV Booths (L1)", sub = "8 Slots + 9th Bar", gloss = "bar-overflow-sink"),
    list(id = "j2_lie_core", x = 600, y = 58, w = 128, h = 64, title = "J2 Lie Core", sub = "SO(n) / IEKF / SPD8", gloss = "lie-group-so-n"),
    list(id = "cuda_engine", x = 750, y = 58, w = 128, h = 64, title = "CUDA Engine", sub = "FP32 Persistent / 4-Bank", gloss = "spd8-packing"),
    list(id = "readout_head", x = 900, y = 58, w = 122, h = 64, title = "Readout Head", sub = "WY / Tied Unembed", gloss = "wy-representation")
  )

  box_svgs <- purrr::map_chr(seq_along(nodes), function(i) {
    n <- nodes[[i]]
    active <- n$id %in% highlight_nodes
    stroke <- if (active) "#EE4000" else "#8C8C8C"
    sw <- if (active) "2.6" else "1.3"
    fill <- if (active) "#FFF5F0" else "#FAFAFA"
    title_col <- if (active) "#B43200" else "#333333"
    sub_col <- if (active) "#7A2300" else "#666666"
    cx <- n$x + n$w / 2

    badge <- if (active) {
      sprintf(
        '<rect x="%d" y="14" width="%d" height="20" rx="10" fill="#EE4000"/><text x="%d" y="28" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">TESTED HERE</text><polygon points="%d,36 %d,36 %d,47" fill="#EE4000"/>',
        round(cx - 46), 92, round(cx), round(cx - 5), round(cx + 5), round(cx)
      )
    } else {
      ""
    }

    arrow <- if (i < length(nodes)) {
      nx <- nodes[[i + 1]]$x
      x1 <- n$x + n$w + 2
      x2 <- nx - 4
      ym <- n$y + n$h / 2
      sprintf(
        '<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#999999" stroke-width="1.6"/><polygon points="%d,%d %d,%d %d,%d" fill="#999999"/>',
        x1, ym, x2, ym, x2 + 3, ym, x2 - 4, ym - 4, x2 - 4, ym + 4
      )
    } else {
      ""
    }

    href <- paste0(rel_prefix, "glossary.html#", n$gloss)
    sprintf(
      '%s<a href="%s"><rect x="%d" y="%d" width="%d" height="%d" rx="8" fill="%s" stroke="%s" stroke-width="%s"/><text x="%d" y="%d" text-anchor="middle" font-size="12.5" font-weight="700" fill="%s">%s</text><text x="%d" y="%d" text-anchor="middle" font-size="10.5" fill="%s">%s</text></a>%s',
      badge, href, n$x, n$y, n$w, n$h, fill, stroke, sw,
      round(cx), n$y + 26, title_col, n$title,
      round(cx), n$y + 45, sub_col, n$sub, arrow
    )
  })

  svg_markup <- sprintf(
    '<svg viewBox="0 0 1040 140" width="100%%" style="max-width:1040px;height:auto;display:block;margin:0 auto;" role="img" aria-label="Unified IMM 7-Subsystem Pipeline">%s</svg>',
    paste(box_svgs, collapse = "")
  )

  cap_txt <- if (nzchar(focus_caption)) focus_caption else "Active tested subsystems highlighted in orangered (#EE4000); click any block for its Glossary metaphor & primary reference."

  as_pandoc_raw_html(
    htmltools::div(
      class = "imm-svg-panel",
      htmltools::HTML(svg_markup),
      htmltools::div(
        class = "imm-svg-caption",
        htmltools::span(cap_txt),
        htmltools::span(
          htmltools::tags$a(href = paste0(rel_prefix, "glossary.html#iekf-riccati"), "IEKF Riccati →"),
          " · ",
          htmltools::tags$a(href = paste0(rel_prefix, "glossary.html#o1-state"), "O(1) State Contract →")
        )
      )
    )
  )
}

render_reviewer_drawer <- function(exp_id = "overview",
                                   manifest = NULL,
                                   author_model = "Gemini 4 Flash",
                                   reviewer_models = "Pending Gate R1/R2 (Gemini 4 Pro)",
                                   status = "PENDING_REVIEW",
                                   rationale = "Awaiting independent Gate R1 contextual review and Gate R2 clean-room blinded audit.",
                                   rel_prefix = NULL) {
  if (is.null(rel_prefix)) {
    rel_prefix <- resolve_rel_prefix()
  }

  notes <- get_reviewer_notes()
  if (!is.null(notes)) {
    note_entry <- notes$pages[[exp_id]] %||% notes$default
    if (!is.null(note_entry)) {
      reviewer_models <- note_entry$reviewer_models %||% reviewer_models
      status <- note_entry$status %||% status
      if (!is.null(note_entry$rationale) && nzchar(note_entry$rationale)) {
        rationale <- note_entry$rationale
      }
    }
  }

  exp_entry <- NULL
  if (!is.null(manifest) && exp_id != "overview") {
    exp_map <- purrr::set_names(manifest$experiments, purrr::map_chr(manifest$experiments, "exp_id"))
    exp_entry <- exp_map[[exp_id]]
  }

  stages_txt <- if (!is.null(exp_entry) && length(exp_entry$csv_stages) > 0) {
    paste(unlist(exp_entry$csv_stages), collapse = ", ")
  } else if (!is.null(exp_entry)) {
    "JSON-backed verification receipts (non-CSV stage)"
  } else {
    "All 37 verified atlas stages"
  }

  rows_txt <- if (!is.null(exp_entry) && length(exp_entry$csv_row_counts) > 0) {
    rc <- exp_entry$csv_row_counts
    paste(purrr::map2_chr(names(rc), rc, ~ sprintf("%s: %s", .x, .y)), collapse = " | ")
  } else if (!is.null(exp_entry)) {
    "0 CSV rows (verified JSON tree / clearance receipts)"
  } else {
    "Full verified atlas bundle (2,244 summary rows; 16,201 seed rows; 810 kernel rows)"
  }

  arts_txt <- if (!is.null(exp_entry) && length(exp_entry$source_artifacts) > 0) {
    paste(unlist(exp_entry$source_artifacts), collapse = ", ")
  } else {
    "atlas/data/*_verified.csv, v1_37_1_wilcoxon.json, v1_38_precursor_verified.json"
  }

  outcome_li <- if (!is.null(exp_entry) && !is.null(exp_entry$outcome_rating)) {
    htmltools::tags$li(
      htmltools::tags$strong("Outcome Rating: "),
      sprintf(
        "%s (%d/%d gates · %.1f%%) | Historical Raw Status: %s",
        exp_entry$outcome_rating,
        as.integer(exp_entry$gates_passed),
        as.integer(exp_entry$gates_total),
        as.numeric(exp_entry$gate_pass_pct),
        exp_entry$raw_audit_status %||% exp_entry$audit_status
      )
    )
  } else {
    NULL
  }

  drawer <- htmltools::tags$details(
    class = "reviewer-audit-drawer",
    htmltools::tags$summary("Reviewer Audit Drawer & Verification Receipts"),
    htmltools::div(
      class = "audit-drawer-body",
      htmltools::tags$ul(
        htmltools::tags$li(htmltools::tags$strong("Experiment ID: "), exp_id),
        outcome_li,
        htmltools::tags$li(htmltools::tags$strong("Review Status: "), status, " — ", rationale),
        htmltools::tags$li(htmltools::tags$strong("CSV Stages Tracked: "), stages_txt),
        htmltools::tags$li(htmltools::tags$strong("Verified Row Counts: "), rows_txt),
        htmltools::tags$li(htmltools::tags$strong("Source Artifacts: "), arts_txt),
        htmltools::tags$li(
          htmltools::tags$strong("Claim Governance Invariants: "),
          htmltools::tags$code("public_beat_claim = false"), " | ",
          htmltools::tags$code("is_general_model = false"), " | ",
          "Excludes ", htmltools::tags$code("stage8b / VOID"), ", ",
          htmltools::tags$code("v1.34"), ", and live ", htmltools::tags$code("v1.38 Stage-C"), "."
        )
      )
    )
  )

  footer <- htmltools::div(
    class = "model-signatures-footer",
    htmltools::span(htmltools::tags$strong("Author / Builder Model: "), author_model),
    htmltools::span(htmltools::tags$strong("Orchestrator Model: "), "Gemini 4 Neon"),
    htmltools::span(htmltools::tags$strong("Reviewer Signature(s): "), reviewer_models)
  )

  as_pandoc_raw_html(htmltools::tagList(drawer, footer))
}
