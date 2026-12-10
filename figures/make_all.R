# Run every figure script (figures/fig_*.R), each in its own R process.
# Used by the pixi task `figures`, which runs from the repository root.
# Exit status: 0 when every script exits 0 (a skipped figure counts as success), else 1.

args <- commandArgs(FALSE)
self <- sub("^--file=", "", args[startsWith(args, "--file=")])
fig_dir <- if (length(self) == 1) dirname(self) else "figures"

scripts <- sort(list.files(fig_dir, pattern = "^fig_.*\\.R$", full.names = TRUE))
rscript <- file.path(R.home("bin"), "Rscript")
failed <- character()
for (s in scripts) {
  status <- system2(rscript, shQuote(s))
  if (!identical(as.integer(status), 0L)) failed <- c(failed, basename(s))
}
if (length(failed) > 0) {
  message(sprintf("figures: %d script(s) failed: %s", length(failed), paste(failed, collapse = ", ")))
  quit(status = 1)
}
cat(sprintf("figures: %d script(s) finished\n", length(scripts)))
