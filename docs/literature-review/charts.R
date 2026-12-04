# Charts for "Neuron Merging: Literature Review" (Dec 2026)
# Base R only (no packages needed). Run: Rscript charts.R
# Data = papers found in this review (35 papers), not the whole field.

out <- "charts"
dir.create(out, showWarnings = FALSE)

ink   <- "#191919"   # primary text
ink2  <- "#666666"   # secondary text
grid  <- "#e6e6e6"
blue  <- "#257de0"; orange <- "#f47230"; aqua <- "#00b894"
yellow <- "#f2a600"; magenta <- "#ee7fac"
fam <- "Liberation Sans"

open_png <- function(name, w = 7, h = 4.2) {
  png(file.path(out, name), width = w, height = h, units = "in", res = 300,
      type = "cairo", family = fam, bg = "white")
}

# ---------- Chart 1: papers per year, by kind of merging ----------
years <- 2015:2026
kinds <- c("Merge units inside one layer",
           "Train units to be the same, then merge",
           "Fold layers after removing activations",
           "Merge whole layers (across depth)",
           "Merge two different models")
cols1 <- c(blue, aqua, orange, yellow, magenta)
m <- matrix(0, nrow = length(kinds), ncol = length(years),
            dimnames = list(kinds, years))
add <- function(k, y, n) m[k, as.character(y)] <<- m[k, as.character(y)] + n
# inside one layer
for (y in c(2015, 2016, 2018, 2020, 2020, 2020, 2021, 2021, 2022, 2023,
            2024, 2024, 2024, 2025, 2025, 2025, 2026, 2026, 2026, 2026)) add(kinds[1], y, 1)
# train-to-identical
for (y in c(2019, 2019, 2022, 2023)) add(kinds[2], y, 1)
# depth folding
for (y in c(2022, 2022, 2023, 2023, 2024, 2026)) add(kinds[3], y, 1)
# whole-layer merging
for (y in c(2021, 2024, 2024)) add(kinds[4], y, 1)
# cross-model
for (y in c(2018, 2024)) add(kinds[5], y, 1)
stopifnot(sum(m) == 35)

open_png("fig1_papers_per_year.png", 7, 4.4)
par(mar = c(3.2, 3.2, 3.6, 1), mgp = c(2, 0.5, 0), tcl = -0.2, col.axis = ink2)
bp <- barplot(m, col = cols1, border = "white", lwd = 1.5, space = 0.35,
              ylim = c(0, 7), axes = FALSE, names.arg = years, cex.names = 0.8)
abline(h = 1:7, col = grid, lwd = 0.8)
barplot(m, col = cols1, border = "white", lwd = 1.5, space = 0.35, add = TRUE,
        axes = FALSE, names.arg = rep("", length(years)))
axis(2, at = 0:7, las = 1, cex.axis = 0.8, lwd = 0, lwd.ticks = 0)
tot <- colSums(m)
text(bp, tot + 0.3, ifelse(tot > 0, tot, ""), cex = 0.8, col = ink)
mtext("Papers found per year, by kind of merging", side = 3, line = 2.2,
      adj = 0, cex = 1.1, font = 2, col = ink)
mtext("Most work merges units inside one layer. Activity grows after 2020. (2026 = Jan to early Dec)",
      side = 3, line = 1.0, adj = 0, cex = 0.75, col = ink2)
legend("topleft", inset = c(0.01, 0.0), legend = kinds, fill = cols1, border = NA,
       bty = "n", cex = 0.72, text.col = ink)
mtext("Papers", side = 2, line = 2, cex = 0.8, col = ink2)
dev.off()

# ---------- helper for horizontal bar charts with "none found" rows ----------
hbar <- function(file, labels, values, title, subtitle, highlight = NULL,
                 xmax = NULL, w = 7, h = 3.6, note = NULL) {
  n <- length(values)
  if (is.null(xmax)) xmax <- max(values) * 1.15
  open_png(file, w, h)
  par(mar = c(2.2, 15, 3.6, 1.5), mgp = c(2, 0.4, 0), tcl = -0.2)
  y <- rev(seq_len(n))
  plot(NA, xlim = c(0, xmax), ylim = c(0.4, n + 0.6), axes = FALSE, xlab = "", ylab = "")
  abline(v = pretty(c(0, xmax)), col = grid, lwd = 0.8)
  colv <- rep(blue, n)
  if (!is.null(highlight)) colv[highlight] <- orange
  rect(0, y - 0.32, values, y + 0.32, col = colv, border = NA)
  zero <- values == 0
  if (any(zero)) {
    rect(0, y[zero] - 0.32, xmax * 0.995, y[zero] + 0.32, col = NA,
         border = "#dc3c3d", lty = 2, lwd = 1.2)
    text(xmax * 0.02, y[zero], "0  -  none found  (open gap)", adj = 0,
         cex = 0.8, font = 2, col = ink)
  }
  text(values[!zero] + xmax * 0.015, y[!zero], values[!zero], adj = 0, cex = 0.8, col = ink)
  axis(2, at = y, labels = labels, las = 1, lwd = 0, cex.axis = 0.82, col.axis = ink)
  axis(1, at = pretty(c(0, xmax)), lwd = 0, cex.axis = 0.75, col.axis = ink2)
  mtext(title, side = 3, line = 2.2, adj = 0, cex = 1.05, font = 2, col = ink,
        at = par("usr")[1] - (par("usr")[2] - par("usr")[1]) * 0.62)
  mtext(subtitle, side = 3, line = 1.0, adj = 0, cex = 0.75, col = ink2,
        at = par("usr")[1] - (par("usr")[2] - par("usr")[1]) * 0.62)
  if (!is.null(note)) mtext(note, side = 1, line = 1.2, adj = 1, cex = 0.65, col = ink2)
  dev.off()
}

# ---------- Chart 2: what tasks were tested ----------
hbar("fig2_tasks_tested.png",
     c("Image classification (CNN)", "Language models (LLM)", "Vision transformers",
       "Object detection", "Segmentation", "YOLO detectors"),
     c(27, 8, 3, 3, 2, 0),
     "What did the 35 papers test on?",
     "Almost all test image classification. Detection is rare. YOLO: nothing found.",
     highlight = 4, xmax = 30,
     note = "Papers can count in more than one row. Detection papers: C-SGD (TNNLS), AutoDFP, LBYL.")

# ---------- Chart 3: kind of merge that exists ----------
hbar("fig3_merge_types.png",
     c("Units inside one layer", "Fold layers (remove activation)",
       "Whole layers across depth", "Single neurons across layers"),
     c(24, 6, 3, 0),
     "Where does the merge happen?",
     "Merging inside one layer is common. Merging single neurons across layers: nothing found.",
     highlight = 3, xmax = 27, h = 3.0)

# ---------- Chart 4: future-work themes ----------
th <- c("Better rule for which units to merge", "Combine with quantization or other methods",
        "Activations other than ReLU", "Limits at high compression",
        "Real speed on hardware", "Choose how much to merge per layer",
        "Transformers and LLMs", "Data-free vs. a little data",
        "Detection and dense tasks", "Merging across layers")
tv <- c(6, 6, 5, 5, 4, 3, 3, 3, 2, 2)
hbar("fig4_future_work.png", th, tv,
     "What do papers say to do next?",
     "Number of papers that name each theme in their future-work or limits text.",
     highlight = c(9, 10), xmax = 7, h = 4.4,
     note = "Orange = your focus areas (detection, cross-layer). Few papers ask for them.")

cat("Charts written to", normalizePath(out), "\n")
