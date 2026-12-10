# Shared theme, palette, label maps, input reading and saving for the paper figures (M10).
#
# Every figure script sources this file. R only reshapes and draws: every number comes from
# the M09 CSV files in results/ (or NMU_RESULTS_DIR). No statistic is computed here.

suppressPackageStartupMessages({
  library(ggplot2)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(scales)
})

NMU_THEME_LOADED <- TRUE
NMU_FONT <- "Liberation Serif"
NMU_BASE_SIZE <- 8
NMU_WIDTH_ONE <- 3.5   # inches, one IEEE column
NMU_WIDTH_TWO <- 7.16  # inches, full page width
NMU_BORDER <- "black"  # border of every data mark
NMU_STROKE <- 0.7      # bold border width of filled shapes 21 to 25
NMU_POINT <- 2.1       # point size

# --- Label maps and palettes (one home; codes as in src/nmu/analysis) ----------------------

# Unlearning methods: nmu.analysis.tables.METHODS and METHOD_LABEL.
METHOD_LEVELS <- c("ft", "neggrad_plus", "scrub", "ssd")
METHOD_LABELS <- c(ft = "FT", neggrad_plus = "NegGrad+", scrub = "SCRUB", ssd = "SSD")
METHOD_COLOURS <- c(ft = "#E69F00", neggrad_plus = "#56B4E9", scrub = "#009E73", ssd = "#D55E00")
METHOD_SHAPES <- c(ft = 21, neggrad_plus = 22, scrub = 24, ssd = 23)

# Compression variants: "<method>-<repair>" as built by nmu.analysis.collect.parse_id.
VARIANT_LEVELS <- c("fold-ar", "fold-calib", "nm_silu-calib", "bn_prune-calib")
VARIANT_LABELS <- c("fold-ar" = "Fold-AR", "fold-calib" = "Fold-calib",
                    "nm_silu-calib" = "NM-SiLU", "bn_prune-calib" = "BN-scale pruning")
VARIANT_COLOURS <- c("fold-ar" = "#0072B2", "fold-calib" = "#56B4E9",
                     "nm_silu-calib" = "#CC79A7", "bn_prune-calib" = "#000000")
VARIANT_SHAPES <- c("fold-ar" = 21, "fold-calib" = 22, "nm_silu-calib" = 24, "bn_prune-calib" = 23)

MODEL_LEVELS <- c("yolov8n", "yolo11n")
MODEL_LABELS <- c(yolov8n = "YOLOv8n", yolo11n = "YOLO11n")
MODEL_SHAPES <- c(yolov8n = 21, yolo11n = 24)

FLIP_LEVELS <- c("confusion", "uniform")
FLIP_LABELS <- c(confusion = "Class confusion", uniform = "Uniform")

PIPELINE_LEVELS <- c("UM", "MU")
PIPELINE_LABELS <- c(UM = "U\u2192M", MU = "M\u2192U")  # unlearn then merge, merge then unlearn
PIPELINE_SHAPES <- c(UM = 21, MU = 24)

RATIO_LEVELS <- c("mild", "strong")
RATIO_LABELS <- c(mild = "Mild", strong = "Strong")

DESIGN_LEVELS <- c("G1", "G2")
DESIGN_LABELS <- c(G1 = "G1", G2 = "G2")  # all channels merged, fixed budget
DESIGN_LINES <- c(G1 = "solid", G2 = "22")

HEADLINE_FLIP <- "confusion"
HEADLINE_RATE <- 10

# --- Scales with fixed limits: a missing level never shifts a colour -------------------------

scale_method_colour <- function(...) {
  scale_colour_manual(name = "Method", values = METHOD_COLOURS, limits = METHOD_LEVELS,
                      labels = METHOD_LABELS, drop = FALSE, ...)
}
scale_method_fill <- function(...) {
  scale_fill_manual(name = "Method", values = METHOD_COLOURS, limits = METHOD_LEVELS,
                    labels = METHOD_LABELS, drop = FALSE, ...)
}
scale_method_shape <- function(...) {
  scale_shape_manual(name = "Method", values = METHOD_SHAPES, limits = METHOD_LEVELS,
                     labels = METHOD_LABELS, drop = FALSE, ...)
}
scale_variant_colour <- function(...) {
  scale_colour_manual(name = "Compression", values = VARIANT_COLOURS, limits = VARIANT_LEVELS,
                      labels = VARIANT_LABELS, drop = FALSE, ...)
}
scale_variant_fill <- function(...) {
  scale_fill_manual(name = "Compression", values = VARIANT_COLOURS, limits = VARIANT_LEVELS,
                    labels = VARIANT_LABELS, drop = FALSE, ...)
}
scale_variant_shape <- function(...) {
  scale_shape_manual(name = "Compression", values = VARIANT_SHAPES, limits = VARIANT_LEVELS,
                     labels = VARIANT_LABELS, drop = FALSE, ...)
}
scale_model_shape <- function(...) {
  scale_shape_manual(name = "Model", values = MODEL_SHAPES, limits = MODEL_LEVELS,
                     labels = MODEL_LABELS, drop = FALSE, ...)
}

# Facet labeller for every code column.
nmu_labeller <- labeller(
  model = MODEL_LABELS, flip_type = FLIP_LABELS, ratio_label = RATIO_LABELS,
  .default = label_value
)

# A dashed reference line at y = 0, labelled directly at one edge of every panel (the side
# where the data leave room). On a log x axis the left edge is x = 0 (log gives -Inf).
nmu_zero_line <- function(label, side = c("left", "right"), log_x = FALSE) {
  side <- match.arg(side)
  x <- if (side == "right") Inf else if (log_x) 0 else -Inf
  list(
    geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.35, colour = "grey30"),
    annotate("text", x = x, y = 0, label = label, hjust = if (side == "right") 1.08 else -0.08,
             vjust = -0.45,
             size = 6.5 / .pt, family = NMU_FONT, colour = "grey30")
  )
}

# --- Theme -----------------------------------------------------------------------------------

theme_nmu <- function(legend_rows = c("horizontal", "vertical")) {
  legend_rows <- match.arg(legend_rows)
  theme_bw(base_size = NMU_BASE_SIZE, base_family = NMU_FONT) +
    theme(
      text = element_text(family = NMU_FONT, colour = "black"),
      plot.title = element_blank(),
      plot.subtitle = element_blank(),
      axis.title = element_text(face = "italic"),
      axis.text = element_text(colour = "black"),
      panel.grid.major = element_line(colour = "grey78", linewidth = 0.35),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey95", colour = "grey40", linewidth = 0.3),
      strip.text = element_text(margin = margin(2, 2, 2, 2)),
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.box = legend_rows,
      legend.title = element_text(face = "plain"),
      legend.margin = margin(0, 0, 0, 0),
      legend.box.spacing = unit(3, "pt"),
      legend.spacing.y = unit(1, "pt"),
      legend.key.size = unit(9, "pt"),
      plot.margin = margin(3, 4, 3, 3)
    )
}

# --- Paths -----------------------------------------------------------------------------------

nmu_results_dir <- function() {
  d <- Sys.getenv("NMU_RESULTS_DIR")
  if (nzchar(d)) d else "results"
}

nmu_out_dir <- function() {
  d <- Sys.getenv("NMU_FIGURES_OUT")
  if (nzchar(d)) d else "figures"
}

# --- Messages and exits ----------------------------------------------------------------------

# A missing column is an error: stop with a clear message and a non-zero exit.
nmu_fail <- function(name, msg) {
  stop(sprintf("fig_%s: %s", name, msg), call. = FALSE)
}

nmu_note <- function(name, msg) {
  cat(sprintf("fig_%s: %s\n", name, msg))
}

# The empty-data rule: a build function returns nmu_skip(...) instead of a plot.
nmu_skip <- function(what) structure(list(what = what), class = "nmu_skip")

# --- Input -----------------------------------------------------------------------------------

# Explicit column types: readr must never guess "logical" from empty or NA-only columns.
NMU_NUMERIC <- c("rate", "p", "g", "ft_epochs", "mean", "ci_low", "ci_high", "n", "seed",
                 "removed_update_share", "mean_ari", "producers", "relapse", "g_u", "g_uc",
                 "compression_ratio")

nmu_col_types <- function(columns) {
  spec <- lapply(columns, function(c) {
    if (c %in% NMU_NUMERIC) readr::col_double() else readr::col_character()
  })
  names(spec) <- columns
  do.call(readr::cols, spec)
}

# Pandas writes booleans as True/False. Read them as text and convert here.
nmu_flag <- function(x) {
  !is.na(x) & tolower(x) %in% c("true", "1")
}

# Read one M09 CSV file. Missing file: no data (NULL). Missing columns: error.
nmu_read <- function(name, file, required) {
  path <- file.path(nmu_results_dir(), file)
  if (!file.exists(path)) {
    return(NULL)
  }
  header <- names(read_csv(path, n_max = 0, show_col_types = FALSE,
                           col_types = readr::cols(.default = readr::col_character())))
  missing <- setdiff(required, header)
  if (length(missing) > 0) {
    nmu_fail(name, sprintf("%s lacks the column(s) %s. Was it renamed in M09? Nothing drawn.",
                           file, paste(missing, collapse = ", ")))
  }
  read_csv(path, col_types = nmu_col_types(header), show_col_types = FALSE, na = c("", "NA"),
           progress = FALSE)
}

# Curve files are long: one row per group and metric. Keep the metrics asked for and put each
# metric's mean, ci_low, ci_high and n into its own columns. Never average rows: a duplicate
# group is an error.
nmu_wide <- function(name, df, keys, metrics) {
  df <- df[df$metric %in% metrics, c(keys, "metric", "mean", "ci_low", "ci_high", "n")]
  dup <- duplicated(df[c(keys, "metric")])
  if (any(dup)) {
    nmu_fail(name, sprintf("%d duplicate rows for the same group and metric. Nothing averaged.",
                           sum(dup)))
  }
  out <- pivot_wider(df, id_cols = all_of(keys), names_from = "metric",
                     values_from = c("mean", "ci_low", "ci_high", "n"),
                     names_glue = "{metric}__{.value}")
  for (m in metrics) {
    for (v in c("mean", "ci_low", "ci_high", "n")) {
      col <- paste0(m, "__", v)
      if (!col %in% names(out)) out[[col]] <- rep(NA_real_, nrow(out))
    }
  }
  out
}

# Print every expected combination of levels that has no row (half-empty facets).
nmu_report_combos <- function(name, df, expected, what = "points", max_items = 24) {
  want <- expand.grid(expected, stringsAsFactors = FALSE)
  have <- unique(as.data.frame(df)[names(expected)])
  have[] <- lapply(have, as.character)
  want[] <- lapply(want, as.character)
  miss <- anti_join(want, have, by = names(expected))
  if (nrow(miss) > 0) {
    text <- apply(miss, 1, function(r) paste(r, collapse = "/"))
    more <- if (length(text) > max_items) sprintf(" and %d more", length(text) - max_items) else ""
    nmu_note(name, sprintf("missing %s (%s): %s%s", what, paste(names(expected), collapse = "/"),
                           paste(head(text, max_items), collapse = ", "), more))
  }
  invisible(miss)
}

# Print levels the figure expects but the data lacks.
nmu_report_missing <- function(name, values, expected, what, labels = NULL) {
  miss <- setdiff(expected, unique(values))
  if (length(miss) > 0) {
    shown <- if (is.null(labels)) miss else unname(labels[miss])
    nmu_note(name, sprintf("missing %s: %s", what, paste(shown, collapse = ", ")))
  }
  invisible(miss)
}

# Print which points rest on fewer seeds than the most complete point of the figure.
nmu_report_seeds <- function(name, n) {
  n <- n[!is.na(n)]
  if (length(n) == 0) return(invisible(NULL))
  top <- max(n)
  low <- sum(n < top)
  if (low > 0) {
    nmu_note(name, sprintf("%d of %d points have fewer seeds than the fullest point (n = %d); lowest n = %d",
                           low, length(n), top, min(n)))
  }
  invisible(NULL)
}

# Print rows the figure leaves out, grouped by the columns that explain why.
nmu_report_left_out <- function(name, df, by, why) {
  if (nrow(df) == 0) return(invisible(NULL))
  groups <- unique(as.data.frame(df)[by])
  groups[] <- lapply(groups, function(x) ifelse(is.na(x), "NA", as.character(x)))
  text <- apply(groups, 1, function(r) paste(paste0(by, "=", trimws(r)), collapse = " "))
  nmu_note(name, sprintf("left out (%s): %s", why, paste(sort(text), collapse = "; ")))
  invisible(NULL)
}

# --- Output ----------------------------------------------------------------------------------

# Draw `plot` (a ggplot, or a function that draws with grid) into a cairo PDF.
nmu_save <- function(name, plot, width, height) {
  out <- nmu_out_dir()
  dir.create(out, showWarnings = FALSE, recursive = TRUE)
  path <- file.path(out, sprintf("fig_%s.pdf", name))
  grDevices::cairo_pdf(path, width = width, height = height, family = NMU_FONT)
  ok <- FALSE
  on.exit(if (!ok) {
    grDevices::dev.off()
    unlink(path)
  }, add = TRUE)
  # An interval limit at 0 on a log axis is drawn to the axis edge on purpose (see
  # fig_side_by_side.R), so this one warning is expected and muffled.
  withCallingHandlers(
    if (is.function(plot)) plot() else print(plot),
    warning = function(w) {
      if (grepl("transformation introduced infinite values", conditionMessage(w))) {
        invokeRestart("muffleWarning")
      }
    }
  )
  grDevices::dev.off()
  ok <- TRUE
  nmu_note(name, sprintf("wrote %s (%.2f x %.2f in)", path, width, height))
  invisible(path)
}

# Entry point of every figure script: build, then save or skip.
nmu_main <- function(name, build, width, height) {
  result <- build()
  if (inherits(result, "nmu_skip")) {
    nmu_note(name, sprintf("no data yet, skipped (%s)", result$what))
    return(invisible(NULL))
  }
  nmu_save(name, result, width, height)
}
