# RQ1: forgetting gap to retraining against time ratio, per unlearning method.
# Input: results/curves_forget_time.csv (setting "sel", rate 10%). Width: one column.

local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[startsWith(a, "--file=")])
  if (!exists("NMU_THEME_LOADED")) {
    source(file.path(if (length(f) == 1) dirname(f) else "figures", "theme_nmu.R"))
  }
})

SIDE_BY_SIDE_COLS <- c("model", "flip_type", "rate", "method", "setting", "ft_epochs",
                       "metric", "mean", "ci_low", "ci_high", "n")

build_side_by_side <- function() {
  name <- "side_by_side"
  df <- nmu_read(name, "curves_forget_time.csv", SIDE_BY_SIDE_COLS)
  if (is.null(df)) return(nmu_skip("curves_forget_time.csv not found"))
  sel <- df[df$setting %in% "sel", ]
  nmu_report_left_out(name, sel[!sel$rate %in% HEADLINE_RATE, ], c("flip_type", "rate"),
                      "the figure shows rate 10% only")
  sel <- sel[sel$rate %in% HEADLINE_RATE, ]
  w <- nmu_wide(name, sel, c("model", "flip_type", "rate", "method"),
                c("d_forget_blp_pts", "time_ratio"))
  w <- w[!is.na(w$d_forget_blp_pts__mean) & !is.na(w$time_ratio__mean), ]
  if (nrow(w) == 0) {
    return(nmu_skip("no selected run at rate 10% with both d_forget_blp_pts and time_ratio"))
  }
  nmu_report_combos(name, w, list(model = MODEL_LEVELS, flip_type = FLIP_LEVELS,
                                  method = METHOD_LEVELS))
  nmu_report_seeds(name, c(w$d_forget_blp_pts__n, w$time_ratio__n))

  # A lower interval limit at or below 0 cannot sit on a log axis: the bar runs to the edge.
  w$x_low <- w$time_ratio__ci_low
  cut <- !is.na(w$x_low) & w$x_low <= 0
  if (any(cut)) {
    nmu_note(name, sprintf("%d time-ratio interval(s) reach 0 or below; drawn to the axis edge",
                           sum(cut)))
    w$x_low[cut] <- 0
  }
  w$flip_type <- factor(w$flip_type, levels = FLIP_LEVELS)
  w$model <- factor(w$model, levels = MODEL_LEVELS)

  ggplot(w, aes(x = time_ratio__mean, y = d_forget_blp_pts__mean)) +
    nmu_zero_line("Retraining", "left", log_x = TRUE) +
    geom_errorbar(aes(ymin = d_forget_blp_pts__ci_low, ymax = d_forget_blp_pts__ci_high,
                      colour = method), width = 0, linewidth = 0.35, na.rm = TRUE) +
    geom_errorbar(aes(xmin = x_low, xmax = time_ratio__ci_high, colour = method),
                  orientation = "y", width = 0, linewidth = 0.35, na.rm = TRUE) +
    geom_point(aes(fill = method, shape = model), colour = NMU_BORDER, size = NMU_POINT,
               stroke = NMU_STROKE) +
    scale_x_log10(labels = label_number(drop0trailing = TRUE)) +
    scale_method_colour() +
    scale_method_fill() +
    scale_model_shape() +
    guides(shape = guide_legend(order = 2, override.aes = list(fill = "grey75")),
           colour = guide_legend(order = 1),
           fill = guide_legend(order = 1, override.aes = list(shape = 21))) +
    facet_wrap(~flip_type, nrow = 1, labeller = nmu_labeller) +
    labs(x = "Time ratio", y = "BLP gap (pts)") +
    theme_nmu("vertical")
}

if (sys.nframe() == 0L) {
  nmu_main("side_by_side", build_side_by_side, width = NMU_WIDTH_ONE, height = 2.9)
}
