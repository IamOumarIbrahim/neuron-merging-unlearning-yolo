# RQ3: relapse of the unlearned models after Fold-AR merging.
# (a) against the channel reduction ratio p (results/curves_relapse_p.csv),
# (b) against the group size g, designs G1 and G2 (results/curves_relapse_g.csv).
# Class confusion at 10%. Width: two columns.

local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[startsWith(a, "--file=")])
  if (!exists("NMU_THEME_LOADED")) {
    source(file.path(if (length(f) == 1) dirname(f) else "figures", "theme_nmu.R"))
  }
})

RELAPSE_P_COLS <- c("model", "flip_type", "rate", "method", "variant", "p", "ratio_label",
                    "metric", "mean", "ci_low", "ci_high", "n")
RELAPSE_G_COLS <- c("model", "flip_type", "rate", "method", "variant", "design", "g",
                    "metric", "mean", "ci_low", "ci_high", "n")

# Rows of one relapse curve file: Fold-AR, class confusion at 10%, metric relapse.
relapse_rows <- function(name, df, keys, label) {
  df <- df[df$metric %in% "relapse", ]
  headline <- df$flip_type %in% HEADLINE_FLIP & df$rate %in% HEADLINE_RATE
  nmu_report_left_out(name, df[!headline, ], c("flip_type", "rate"),
                      sprintf("%s shows class confusion at 10%% only", label))
  df <- df[headline, ]
  nmu_report_left_out(name, df[!df$variant %in% "fold-ar", ], "variant",
                      sprintf("%s shows Fold-AR only", label))
  df <- df[df$variant %in% "fold-ar" & df$method %in% METHOD_LEVELS, ]
  w <- nmu_wide(name, df, keys, "relapse")
  names(w) <- sub("^relapse__", "", names(w))
  w <- w[!is.na(w$mean), ]
  w$model <- factor(w$model, levels = MODEL_LEVELS)
  w
}

relapse_layers <- function(dodge, log_x = FALSE) {
  list(
    nmu_zero_line("No relapse", "right", log_x = log_x),
    geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0, linewidth = 0.35,
                  linetype = "solid", position = dodge, na.rm = TRUE),
    geom_point(aes(fill = method, shape = method), colour = NMU_BORDER, size = NMU_POINT,
               stroke = NMU_STROKE, position = dodge),
    scale_method_colour(),
    scale_method_fill(),
    scale_method_shape(),
    guides(colour = guide_legend(order = 1), fill = guide_legend(order = 1),
           shape = guide_legend(order = 1)),
    facet_wrap(~model, nrow = 1, labeller = nmu_labeller),
    theme_nmu("horizontal")
  )
}

relapse_plot_p <- function(w) {
  dodge <- position_dodge(width = 0.025)
  ggplot(w, aes(x = p, y = mean, colour = method, group = method)) +
    geom_line(linewidth = 0.45, position = dodge) +
    relapse_layers(dodge) +
    scale_x_continuous(labels = label_percent(accuracy = 1), breaks = sort(unique(w$p))) +
    labs(x = "Merge ratio p", y = "Relapse (pts)", tag = "(a)")
}

relapse_plot_g <- function(w) {
  dodge <- position_dodge(width = 0.08)
  ggplot(w, aes(x = g, y = mean, colour = method, group = interaction(method, design))) +
    geom_line(aes(linetype = design), linewidth = 0.45, position = dodge) +
    relapse_layers(dodge, log_x = TRUE) +
    scale_x_log10(breaks = sort(unique(w$g))) +
    scale_linetype_manual(name = "Design", values = DESIGN_LINES, limits = DESIGN_LEVELS,
                          labels = DESIGN_LABELS, drop = FALSE) +
    guides(linetype = guide_legend(order = 2, override.aes = list(shape = NA,
                                                                  colour = "grey20"))) +
    labs(x = "Group size g", y = "Relapse (pts)", tag = "(b)") +
    theme(legend.key.width = unit(18, "pt"))
}

# The bottom legend of a plot, as a grob.
relapse_legend <- function(plot) {
  g <- ggplotGrob(plot)
  g$grobs[[which(g$layout$name == "guide-box-bottom")]]
}

build_relapse <- function() {
  name <- "relapse"
  dp <- nmu_read(name, "curves_relapse_p.csv", RELAPSE_P_COLS)
  dg <- nmu_read(name, "curves_relapse_g.csv", RELAPSE_G_COLS)
  wp <- if (is.null(dp)) NULL else relapse_rows(name, dp, c("model", "method", "p"), "panel (a)")
  wg <- if (is.null(dg)) NULL else relapse_rows(name, dg, c("model", "method", "design", "g"),
                                                "panel (b)")
  has_p <- !is.null(wp) && nrow(wp) > 0
  has_g <- !is.null(wg) && nrow(wg) > 0
  if (!has_p && !has_g) {
    return(nmu_skip("no Fold-AR relapse row in curves_relapse_p.csv or curves_relapse_g.csv"))
  }
  if (has_p) {
    nmu_report_combos(name, wp, list(model = MODEL_LEVELS, method = METHOD_LEVELS),
                      "curves in panel (a)")
    nmu_report_seeds(name, wp$n)
  } else {
    nmu_note(name, "panel (a) has no data yet (relapse against p); drawing panel (b) only")
  }
  if (has_g) {
    nmu_report_combos(name, wg, list(model = MODEL_LEVELS, method = METHOD_LEVELS,
                                     design = DESIGN_LEVELS), "curves in panel (b)")
    nmu_report_seeds(name, wg$n)
  } else {
    nmu_note(name, "panel (b) has no data yet (relapse against g); drawing panel (a) only")
  }
  plots <- list()
  if (has_p) plots$p <- relapse_plot_p(wp)
  if (has_g) plots$g <- relapse_plot_g(wg)
  if (length(plots) == 1) return(plots[[1]])

  draw <- function() {
    grid::grid.newpage()  # first: measuring the legend below would otherwise open a blank page
    legend <- relapse_legend(plots$g)
    fixed <- legend$heights[grid::unitType(legend$heights) != "null"]
    legend_h <- grid::convertHeight(sum(fixed), "in", valueOnly = TRUE) + 0.06
    lay <- grid::grid.layout(2, 2, heights = grid::unit(c(1, legend_h), c("null", "in")))
    grid::pushViewport(grid::viewport(layout = lay))
    bare <- theme(legend.position = "none")
    print(plots$p + bare, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 1))
    print(plots$g + bare, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 2))
    grid::pushViewport(grid::viewport(layout.pos.row = 2, layout.pos.col = 1:2))
    grid::grid.draw(legend)
    grid::popViewport(2)
  }
  attr(draw, "plots") <- plots
  draw
}

if (sys.nframe() == 0L) {
  nmu_main("relapse", build_relapse, width = NMU_WIDTH_TWO, height = 2.7)
}
