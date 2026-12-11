# M10 report: figures in R

The five paper figures are ready as R scripts in `figures/`. They read the M09 CSV files and only reshape and draw. Today every input has a header and no rows, so every script prints "no data yet" and writes no PDF. The same command draws the real figures when the queue is done. Every acceptance test passes (output at the end). Nothing was pushed.

## What was built

| File | Content |
|---|---|
| `figures/pixi.toml`, `figures/pixi.lock` | A separate pixi workspace for R. The root `pixi.toml` and `pixi.lock` are unchanged. |
| `figures/theme_nmu.R` | Theme, palette, label maps, scales with fixed limits, input reading with column checks and explicit column types, the empty-data rule, reports of what is missing or left out, the save helper |
| `figures/fig_side_by_side.R` | RQ1, forgetting gap against time ratio |
| `figures/fig_compression.R` | RQ1, test mAP against p for the four compressions |
| `figures/fig_order.R` | RQ2, dumbbell of U→M and M→U against R→M |
| `figures/fig_relapse.R` | RQ3, relapse against p (a) and against g (b) |
| `figures/fig_mechanism.R` | H3.3, relapse against removed-update share |
| `figures/make_all.R` | Runs every `fig_*.R` in its own R process. Exit 1 if any script fails. |
| `tests/figures_helpers.py` | Runs R through the figures workspace, reads `pdfinfo` and `pdffonts` |
| `tests/test_figures_env.py` | 4 tests: pinned manifest, packages load, R comes from `figures/.pixi`, root manifest unchanged |
| `tests/test_figures.py` | 36 tests (see Tests), 38 after Fix 1 |
| `tests/fixtures/figures/*.csv` | Synthetic M09 files with the exact M09 headers: 2 models, 4 methods, all variants, 3 seeds in `mechanism.csv`, plus rows each figure must leave out |

Run it from the repository root:

```bash
pixi run --manifest-path figures/pixi.toml figures
```

`NMU_RESULTS_DIR` changes the input folder (default `results/`), `NMU_FIGURES_OUT` the output folder (default `figures/`).

## Figures

| Script | Input | Filter | Size (in) |
|---|---|---|---|
| `fig_side_by_side.R` | `curves_forget_time.csv`: `d_forget_blp_pts`, `time_ratio` | `setting == "sel"`, rate 10%, both flip types as facets | 3.5 × 2.9 |
| `fig_compression.R` | `curves_compression.csv`: `test_map_pts` | class confusion 10%, Fold-AR, Fold-calib, NM-SiLU, BN-scale pruning, no recovery or recovery with the own view (Fix 1) | 7.16 × 2.6 |
| `fig_order.R` | `curves_order.csv`: `to_rm_forget_blp_pts` | class confusion 10%, UM and MU, Fold-AR, with recovery, mild and strong | 7.16 × 2.1 |
| `fig_relapse.R` | `curves_relapse_p.csv`, `curves_relapse_g.csv`: `relapse` | class confusion 10%, Fold-AR, designs G1 and G2 in (b) | 7.16 × 2.7 |
| `fig_mechanism.R` | `mechanism.csv`: `removed_update_share`, `relapse` | every row with both values | 3.5 × 2.9 |

Every script prints the rows it leaves out (for example `fig_compression: left out (not one of the four compressions): variant=fold-none; variant=nm_vanilla-calib`), every expected model, method, variant or design that has no row, and the points with fewer seeds than the fullest point.

## Pinned R packages (conda-forge, linux-64)

| Package | Version |
|---|---|
| `r-base` | 4.5.3 |
| `r-ggplot2` | 4.0.5 |
| `r-ggrepel` | 0.9.8 |
| `r-readr` | 2.2.0 |
| `r-dplyr` | 1.2.1 |
| `r-tidyr` | 1.3.2 |
| `r-scales` | 1.4.0 |

**r-base is 4.5.3, not 4.6.** conda-forge has r-base 4.6.2, but `r-scales`, `r-ggplot2` and `r-ggrepel` have no R 4.6 builds yet, so the solve fails. 4.5.3 is the newest r-base that solves. ggrepel is installed but not used. The fonts come from the system (Liberation Serif through the workspace's fontconfig).

## How it works

- **One palette.** `theme_nmu.R` holds one named colour vector for methods and one for compressions. Every figure uses `scale_*_manual(values = ..., limits = ...)` with the fixed level list, so a missing method never shifts a colour.
- **Missing columns are errors.** Each script checks its columns before reading. A missing column stops it with, for example, `fig_order: curves_order.csv lacks the column(s) mean. Was it renamed in M09? Nothing drawn.` and exit 1.
- **Missing rows are not errors.** No usable row: `fig_<name>: no data yet, skipped (<what is missing>)`, no PDF, exit 0. A missing input file counts as no data. In `fig_relapse.R`, if one panel has no data the other is drawn at full width.
- **Explicit column types.** Every column is text except a fixed list of numeric columns. readr never guesses. Pandas writes `recovery` as `True` or `False`, read as text and converted.
- **No averaging.** Curve files are pivoted on `metric`. Two rows for the same group and metric stop the script with an error. A ratio label `mild,strong` is one point shown in both the mild and the strong column of `fig_order.R`.
- **Log axis.** A time-ratio interval whose lower limit is 0 or below cannot sit on the log axis. The bar runs to the axis edge, and the script prints how many.

## Figure rules and the PNG check

The team lead's figure rules came in during the work (Figures section of the global rules). Where they were stricter than the prompt they won. The changes: bold point borders (black, stroke 0.7, filled shapes 21 to 24), short axis and legend labels of one or two words, a stronger major grid (grey78, 0.35), and a direct label on each dashed zero line.

I rendered every fixture PDF with `pdftoppm -png -r 150` and looked at each image against this list.

| Rule | Side by side | Compression | Order | Relapse | Mechanism |
|---|---|---|---|---|---|
| Okabe-Ito, one colour per method or variant | ✔ | ✔ | ✔ | ✔ | ✔ |
| Close series also differ by shape or line | ✔ shape = model | ✔ shape = variant, line = recovery | ✔ shape = order | ✔ shape = method, line = design | ✔ shape = model |
| No overlapping text | ✔ | ✔ | ✔ | ✔ | ✔ |
| Liberation Serif only, short labels | ✔ | ✔ | ✔ | ✔ | ✔ |
| Legend below the x axis, horizontal | ✔ two rows | ✔ two rows | ✔ | ✔ one row, shared by both panels | ✔ two rows |
| Italic axis titles | ✔ | ✔ | ✔ | ✔ | ✔ |
| Clear major grid | ✔ | ✔ | ✔ | ✔ | ✔ |
| Bold border on every point | ✔ | ✔ | ✔ dumbbell ends | ✔ | ✔ |
| No title in the image | ✔ | ✔ | ✔ | ✔ only the panel tags (a) and (b) | ✔ |
| Reference line labelled directly | ✔ "Retraining" | no reference line | R→M named in the x-axis title | ✔ "No relapse" | ✔ "No relapse" |

What I fixed after looking: the relapse PDF had a blank first page (measuring the legend opened a page), the method legend keys were black in the side-by-side figure, the compression legend ran off the page, the model facets were in the wrong order, the "No relapse" label sat on the data at p = 10% (moved to the right edge), and the recovery points were hard to tell apart when a recovery series has only one point.

**Notes for the captions** (captions go in the LaTeX, black, not italic):

- Side by side: "BLP gap" is forget BLP minus retraining of the same seed. Bars are 95% intervals on both axes. The time-ratio axis is logarithmic.
- Compression: dashed lines and white-centred points are after the recovery fine-tune on the model's own training data (Fix 1, was "retain view"). Points are shifted slightly sideways per series so the bars do not hide each other. "BN-scale pruning" is the pruning baseline.
- Order: U→M is unlearn then merge, M→U is merge then unlearn. 0 is retrain-then-merge (R→M). The thin bars above (U→M) and below (M→U) each row are 95% intervals.
- Relapse: G1 merges every channel in groups of g, G2 keeps p at the strong ratio. Points are dodged sideways.
- Mechanism: ρ and its interval come from `hypotheses.csv` and go in the text, not the image.

## Decisions I made (please check)

1. **Rate and flip type.** Every figure shows class confusion at 10% except the side-by-side figure, which shows both flip types at 10% (facets). Other rates, flip types, variants and recovery views are left out and printed.
2. **Recovery view retain** is left out of the compression figure. Fix 1: block B recovers on each model's own training view, so the figure draws `own` rows (legend "Own data"). The first version drew `retain` rows, as the prompt asked, and would show no recovered point for the original models.
3. **Height.** Widths are fixed by the prompt. Heights are my choice (2.1 to 2.9 inches).
4. **Seeds.** Curve files only carry `n`. A script prints the points with fewer seeds than the fullest point of that figure. `mechanism.csv` has a `seed` column, so the mechanism figure prints every missing model, method and seed.
5. **The relapse panels** are two ggplots placed with grid. The legend of panel (b) is shared, since it holds both the method and the design keys.

## Tests

| Test | What it checks |
|---|---|
| `test_writes_one_pdf_of_the_right_width` (5) | One PDF, one page, width within 0.01 inch, no warning |
| `test_only_liberation_serif_embedded` (5) | `pdffonts` lists only LiberationSerif variants, all embedded |
| `test_missing_column_stops_with_a_clear_message` (12) | Each input without `model` or its value column: non-zero exit, clear message, no PDF |
| `test_header_only_inputs_are_skipped` (5) | Exit 0, "no data yet", no PDF |
| `test_rows_without_usable_data_are_skipped` | Rows exist but none fit (rate 5% only): skipped |
| `test_relapse_draws_one_panel_when_the_other_is_empty` | One panel at full width |
| `test_scripts_report_what_they_leave_out` | Left-out and seed messages |
| `test_same_method_same_colour_in_every_figure` | The palette in R, and the colour and fill scales of every built plot |
| `test_missing_method_does_not_shift_colours` | Without FT and NegGrad+ rows, SCRUB and SSD keep their colours |
| `test_theme_follows_the_figure_rules` | Every built plot: italic axis titles, legend bottom and horizontal, major grid on both axes, Liberation Serif 8 pt, no title, point borders black with stroke at least 0.6, serif text labels |
| `test_task_runs_every_script`, `test_task_succeeds_on_header_only_inputs` | The pixi task |
| `test_fixture_headers_match_m09` | Fixture headers equal the headers of the real `results/` files |

Test order: the environment test was run and seen failing before the manifest existed. The figure tests were written after the first version of the scripts, so they were not seen failing first. To check that they can fail, I broke the theme on purpose (legend on the right, plain axis titles, another SCRUB colour): the three colour and theme tests failed, and passed again after the change was undone.

The figure tests run R about 40 times and take about 50 seconds. They are not marked slow, so `pixi run test` runs them.

## Acceptance output

All seven commands exit with 0. Run on 2026-12-11 on commit `b8d6cfb` (scripts, fixtures and tests). The last command shows only this report, which was not committed yet. After its commit `git status --short` is empty. The `pdffonts` loop prints nothing because no real figure exists yet.

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
.......................................s................................ [ 15%]
........................................................................ [ 31%]
........................................................................ [ 46%]
........................................................................ [ 62%]
........................................................................ [ 77%]
........................................................................ [ 93%]
...............................                                          [100%]
=============================== warnings summary ===============================
tests/test_compress_baselines.py: 9 warnings
tests/test_fold.py: 12 warnings
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1569420) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
462 passed, 1 skipped, 104 deselected, 21 warnings in 317.66s (0:05:17)
(exit 0)

$ pixi run pytest -q tests/test_figures_env.py tests/test_figures.py
........................................                                 [100%]
40 passed in 48.90s
(exit 0)

$ pixi run --manifest-path figures/pixi.toml figures
✨ Pixi task (figures): Rscript figures/make_all.R
fig_compression: no data yet, skipped (no test_map_pts row for Fold-AR, Fold-calib, NM-SiLU or BN-scale pruning)
fig_mechanism: no data yet, skipped (no row with both removed_update_share and relapse)
fig_order: no data yet, skipped (no UM or MU row of to_rm_forget_blp_pts for Fold-AR with recovery)
fig_relapse: no data yet, skipped (no Fold-AR relapse row in curves_relapse_p.csv or curves_relapse_g.csv)
fig_side_by_side: no data yet, skipped (no selected run at rate 10% with both d_forget_blp_pts and time_ratio)
figures: 5 script(s) finished
(exit 0)

$ for f in figures/*.pdf; do [ -e "$f" ] && pdffonts "$f" | tail -n +3 | awk '{print $1}' ; done | sort -u
(exit 0)

$ git diff --quiet HEAD -- pixi.toml pixi.lock && echo "root manifest unchanged"
root manifest unchanged
(exit 0)

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
(exit 0)

$ git status --short
?? docs/modules/M10_report.md
(exit 0)
```

## Open issues

1. **No real figure yet.** Every input is header-only today. Re-run `pixi run --manifest-path figures/pixi.toml figures` after the queue and `make_tables.py`, look at each PDF, and commit them.
2. **Direct labels on real data.** "Retraining" sits at the left edge and "No relapse" at the right edge of the zero line, where the fixture data leave room. Real data may put points there. Check when the real figures exist.
3. **Natural and forced class pairs** (M09 open issue 2) are not in any figure.
4. **Poppler's default renderer** (`pdftoppm`) shows a small gap in the rotated italic "Relapse" at 150 dpi. `pdftocairo` does not. The PDF text is fine.
5. **The fixture generator** was a one-off script and is not in the repository. The fixtures are small, and each test edits a copy of them.
