# RQ1: test mAP50-95 against the channel reduction ratio p for the four compressions of the
# original models, without and with the recovery fine-tune on each model's own training data
# (own view: block B keeps the bad labels, the owner does not know about them). Rows with the
# retain view are left out. Whole model, no group-size design.
# Input: results/curves_compression.csv. Width: two columns.

local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[startsWith(a, "--file=")])
  if (!exists("NMU_THEME_LOADED")) {
    source(file.path(if (length(f) == 1) dirname(f) else "figures", "theme_nmu.R"))
  }
})

COMPRESSION_COLS <- c("model", "flip_type", "rate", "variant", "compression", "repair", "p",
                      "ratio_label", "recovery", "recovery_view", "metric", "mean", "ci_low",
                      "ci_high", "n")
RECOVERY_LEVELS <- c("none", "own")
RECOVERY_LABELS <- c(none = "None", own = "Own data")  # recovery fine-tune on the own view
RECOVERY_LINES <- c(none = "solid", own = "22")

build_compression <- function() {
  name <- "compression"
  df <- nmu_read(name, "curves_compression.csv", COMPRESSION_COLS)
  if (is.null(df)) return(nmu_skip("curves_compression.csv not found"))
  df <- df[df$metric %in% "test_map_pts", ]
  rec <- nmu_flag(df$recovery)
  df$series <- ifelse(!rec, "none", ifelse(df$recovery_view %in% "own", "own", NA))

  headline <- df$flip_type %in% HEADLINE_FLIP & df$rate %in% HEADLINE_RATE
  nmu_report_left_out(name, df[!headline, ], c("flip_type", "rate"),
                      "the figure shows class confusion at 10% only")
  df <- df[headline, ]
  nmu_report_left_out(name, df[!df$variant %in% VARIANT_LEVELS, ], "variant",
                      "not one of the four compressions")
  df <- df[df$variant %in% VARIANT_LEVELS, ]
  nmu_report_left_out(name, df[is.na(df$series), ], "recovery_view",
                      "recovery view is not own")
  df <- df[!is.na(df$series) & !is.na(df$p), ]

  w <- nmu_wide(name, df, c("model", "variant", "series", "p"), "test_map_pts")
  w <- w[!is.na(w$test_map_pts__mean), ]
  if (nrow(w) == 0) {
    return(nmu_skip("no test_map_pts row for Fold-AR, Fold-calib, NM-SiLU or BN-scale pruning"))
  }
  nmu_report_combos(name, w, list(model = MODEL_LEVELS, variant = VARIANT_LEVELS,
                                  series = RECOVERY_LEVELS), "series")
  nmu_report_seeds(name, w$test_map_pts__n)

  # Fixed small x offsets per series (not a dodge), so every layer and subset lines up.
  w$model <- factor(w$model, levels = MODEL_LEVELS)
  slot <- (match(w$variant, VARIANT_LEVELS) - 1) * 2 + match(w$series, RECOVERY_LEVELS)
  w$x <- w$p + (slot - 4.5) * 0.004
  rec <- w[w$series == "own", ]

  ggplot(w, aes(x = x, y = test_map_pts__mean, colour = variant, linetype = series,
                group = interaction(variant, series))) +
    geom_line(linewidth = 0.45) +
    geom_errorbar(aes(ymin = test_map_pts__ci_low, ymax = test_map_pts__ci_high),
                  width = 0, linewidth = 0.35, linetype = "solid", na.rm = TRUE) +
    geom_point(aes(fill = variant, shape = variant), colour = NMU_BORDER, size = NMU_POINT,
               stroke = NMU_STROKE) +
    # Points after a recovery fine-tune get a white centre (they may stand alone).
    geom_point(data = rec, colour = "white", shape = 16, size = 0.7, show.legend = FALSE) +
    scale_x_continuous(labels = label_percent(accuracy = 1), breaks = sort(unique(w$p))) +
    scale_variant_colour() +
    scale_variant_fill() +
    scale_variant_shape() +
    scale_linetype_manual(name = "Recovery", values = RECOVERY_LINES, limits = RECOVERY_LEVELS,
                          labels = RECOVERY_LABELS, drop = FALSE) +
    guides(linetype = guide_legend(order = 2, override.aes = list(shape = NA, colour = "grey20")),
           colour = guide_legend(order = 1), fill = guide_legend(order = 1),
           shape = guide_legend(order = 1)) +
    facet_wrap(~model, nrow = 1, labeller = nmu_labeller) +
    labs(x = "Merge ratio p", y = "mAP50-95 (pts)") +
    theme_nmu("vertical") +
    theme(legend.key.width = unit(18, "pt"))
}

if (sys.nframe() == 0L) {
  nmu_main("compression", build_compression, width = NMU_WIDTH_TWO, height = 2.6)
}
