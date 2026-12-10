# H3.3: relapse against the share of the unlearning update that merging removes.
# One point per row of results/mechanism.csv (model, seed, method, p). No fitted line and no
# rho in the image: rho and its interval are in hypotheses.csv. Width: one column.

local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[startsWith(a, "--file=")])
  if (!exists("NMU_THEME_LOADED")) {
    source(file.path(if (length(f) == 1) dirname(f) else "figures", "theme_nmu.R"))
  }
})

MECHANISM_COLS <- c("model", "flip_type", "rate", "seed", "method", "p",
                    "removed_update_share", "relapse")

build_mechanism <- function() {
  name <- "mechanism"
  df <- nmu_read(name, "mechanism.csv", MECHANISM_COLS)
  if (is.null(df)) return(nmu_skip("mechanism.csv not found"))
  df <- df[!is.na(df$removed_update_share) & !is.na(df$relapse), ]
  if (nrow(df) == 0) return(nmu_skip("no row with both removed_update_share and relapse"))
  nmu_report_left_out(name, df[!df$method %in% METHOD_LEVELS, ], "method", "unknown method code")
  df <- df[df$method %in% METHOD_LEVELS, ]
  nmu_report_combos(name, df, list(model = MODEL_LEVELS, method = METHOD_LEVELS))
  seeds <- sort(unique(df$seed))
  nmu_report_combos(name, df, list(model = MODEL_LEVELS, method = METHOD_LEVELS, seed = seeds),
                    "seeds")

  ggplot(df, aes(x = removed_update_share, y = relapse)) +
    nmu_zero_line("No relapse", "right") +
    geom_point(aes(fill = method, shape = model), colour = NMU_BORDER, size = NMU_POINT,
               stroke = NMU_STROKE) +
    scale_x_continuous(labels = label_percent(accuracy = 1)) +
    scale_method_fill() +
    scale_model_shape() +
    guides(fill = guide_legend(order = 1, override.aes = list(shape = 21)),
           shape = guide_legend(order = 2, override.aes = list(fill = "grey75"))) +
    labs(x = "Removed share", y = "Relapse (pts)") +
    theme_nmu("vertical")
}

if (sys.nframe() == 0L) {
  nmu_main("mechanism", build_mechanism, width = NMU_WIDTH_ONE, height = 2.9)
}
