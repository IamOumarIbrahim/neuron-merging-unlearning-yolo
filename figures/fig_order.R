# RQ2: forget BLP of unlearn-then-merge (UM) and merge-then-unlearn (MU), each minus
# retrain-then-merge, one row per unlearning method. Fold-AR with recovery.
# Input: results/curves_order.csv. Width: two columns.

local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[startsWith(a, "--file=")])
  if (!exists("NMU_THEME_LOADED")) {
    source(file.path(if (length(f) == 1) dirname(f) else "figures", "theme_nmu.R"))
  }
})

ORDER_COLS <- c("model", "flip_type", "rate", "pipeline", "method", "variant", "ratio_label",
                "recovery", "metric", "mean", "ci_low", "ci_high", "n")
ORDER_METRIC <- "to_rm_forget_blp_pts"

build_order <- function() {
  name <- "order"
  df <- nmu_read(name, "curves_order.csv", ORDER_COLS)
  if (is.null(df)) return(nmu_skip("curves_order.csv not found"))
  df <- df[df$metric %in% ORDER_METRIC & df$pipeline %in% PIPELINE_LEVELS, ]
  headline <- df$flip_type %in% HEADLINE_FLIP & df$rate %in% HEADLINE_RATE
  nmu_report_left_out(name, df[!headline, ], c("flip_type", "rate"),
                      "the figure shows class confusion at 10% only")
  df <- df[headline & df$variant %in% "fold-ar" & nmu_flag(df$recovery), ]
  # A ratio that is both mild and strong ("mild,strong") is one point shown in both columns.
  df <- separate_rows(df, ratio_label, sep = ",")
  df <- df[df$ratio_label %in% RATIO_LEVELS & df$method %in% METHOD_LEVELS, ]

  w <- nmu_wide(name, df, c("model", "ratio_label", "method", "pipeline"), ORDER_METRIC)
  names(w) <- sub(paste0("^", ORDER_METRIC, "__"), "", names(w))
  w <- w[!is.na(w$mean), ]
  if (nrow(w) == 0) {
    return(nmu_skip("no UM or MU row of to_rm_forget_blp_pts for Fold-AR with recovery"))
  }
  nmu_report_combos(name, w, list(model = MODEL_LEVELS, ratio_label = RATIO_LEVELS,
                                  method = METHOD_LEVELS, pipeline = PIPELINE_LEVELS))
  nmu_report_seeds(name, w$n)

  w$method <- factor(w$method, levels = rev(METHOD_LEVELS))
  w$model <- factor(w$model, levels = MODEL_LEVELS)
  w$ratio_label <- factor(w$ratio_label, levels = RATIO_LEVELS)
  seg <- pivot_wider(w[c("model", "ratio_label", "method", "pipeline", "mean")],
                     names_from = "pipeline", values_from = "mean")
  for (p in PIPELINE_LEVELS) if (!p %in% names(seg)) seg[[p]] <- NA_real_
  seg <- seg[!is.na(seg$UM) & !is.na(seg$MU), ]
  um <- w[w$pipeline == "UM", ]
  mu <- w[w$pipeline == "MU", ]

  ggplot(w, aes(y = method)) +
    geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.35, colour = "grey30") +
    geom_segment(data = seg, aes(x = UM, xend = MU, yend = method, colour = method),
                 linewidth = 0.8, alpha = 0.6) +
    geom_errorbar(data = um, aes(xmin = ci_low, xmax = ci_high, colour = method),
                  orientation = "y", width = 0.1, linewidth = 0.3,
                  position = position_nudge(y = 0.2), na.rm = TRUE) +
    geom_errorbar(data = mu, aes(xmin = ci_low, xmax = ci_high, colour = method),
                  orientation = "y", width = 0.1, linewidth = 0.3,
                  position = position_nudge(y = -0.2), na.rm = TRUE) +
    geom_point(aes(x = mean, fill = method, shape = pipeline), colour = NMU_BORDER,
               size = NMU_POINT + 0.2, stroke = NMU_STROKE) +
    scale_y_discrete(labels = METHOD_LABELS, drop = FALSE) +
    scale_method_colour(guide = "none") +
    scale_method_fill(guide = "none") +
    scale_shape_manual(name = "Order", values = PIPELINE_SHAPES, limits = PIPELINE_LEVELS,
                       labels = PIPELINE_LABELS, drop = FALSE) +
    guides(shape = guide_legend(override.aes = list(fill = "grey75"))) +
    facet_grid(cols = vars(model, ratio_label), labeller = nmu_labeller) +
    labs(x = "BLP gap to R\u2192M (pts)", y = "Method") +
    theme_nmu("horizontal")
}

if (sys.nframe() == 0L) {
  nmu_main("order", build_order, width = NMU_WIDTH_TWO, height = 2.1)
}
