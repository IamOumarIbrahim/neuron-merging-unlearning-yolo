# M10: figures in R

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. Headline setting: class-confusion flips at 10%.
3. The paper is a 6-page IEEE conference paper (IEEEtran, A4, two columns). Figures must read well at one column width (3.5 inches) or full width (7.16 inches).
4. Design: `docs/STUDY_SPEC.md` (Sections 4, 11 and 13). The result tables come from module M09: read `docs/modules/M09_report.md` for every CSV file and its columns.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## Your task

Draw the paper's figures in R from the CSV files in `results/`. Python (M09) computes every number. R only reshapes and draws.

**Out of scope:** computing any statistic in R (no means, intervals, differences or correlations; if a number is missing in the CSV files, report it), paper text, captions inside images, any change to `src/`, `scripts/`, `configs/` or the root `pixi.toml` and `pixi.lock`.

## The queue runs now. This changes two things.

1. **Do not touch the root `pixi.toml` or `pixi.lock`.** Every queue job starts with `pixi run python ...` from the repository root. A changed root manifest can make pixi re-solve or reinstall the main environment while a job runs. Put the R environment in its own manifest: `figures/pixi.toml` (a separate pixi workspace), run as `pixi run --manifest-path figures/pixi.toml <task>`.
2. **Most results do not exist yet.** Today only block T is done, so most CSV files in `results/` have a header and no rows. Every script must handle this: when its input has no usable rows, it prints `fig_<name>: no data yet, skipped (<what is missing>)`, writes no PDF and exits with 0. When some rows exist but a method, model or seed is missing, it draws what exists and prints what is missing. Real figures appear when the parent re-runs the task after the queue ends.

## House rules for figures (fixed, from the team)

- R with ggplot2, plus ggrepel only if needed. Every figure is one R script in `figures/`.
- Colours: the Okabe-Ito palette. One named colour per method, the same in every figure. Unlearning methods: FT `#E69F00`, NegGrad+ `#56B4E9`, SCRUB `#009E73`, SSD `#D55E00`. Compression variants: Fold-AR `#0072B2`, Fold-calib `#56B4E9`, NM-SiLU `#CC79A7`, BN-scale pruning `#000000`. Where two series sit close, also vary the shape or line type.
- Font: Liberation Serif everywhere (installed on this PC, `fc-list | grep "Liberation Serif"`), 8 pt base size.
- **The legend always goes below the x axis**, horizontal if it fits, never on the plot area.
- Axis titles in italic. A clear grid (major grid lines on). Points and bars get a dark border.
- No title inside the image. Captions live in the LaTeX file.
- Output: PDF through `cairo_pdf`, fonts embedded. Widths 3.5 inches (one column) or 7.16 inches (two columns).

## Environment

The system R has no ggplot2. Create `figures/pixi.toml` with channel conda-forge, platform linux-64, and these packages pinned to exact versions: `r-base` (the newest 4.x on conda-forge), `r-ggplot2`, `r-ggrepel`, `r-readr`, `r-dplyr`, `r-tidyr`, `r-scales`. Commit its `figures/pixi.lock`. Add the task `figures` that runs every figure script with the repository root as the working directory. Do not install anything into the system R or a user library.

The input folder is `results/` by default. The environment variable `NMU_RESULTS_DIR` overrides it (for tests). The output folder is `figures/` by default, overridden by `NMU_FIGURES_OUT`.

## Inputs (M09 CSV files, long format unless noted)

Curve files have the group columns, then `metric`, `mean`, `ci_low`, `ci_high`, `n`. Pivot on `metric` to put two metrics on two axes. Never average rows.

| File | Group columns | Metrics used here |
|---|---|---|
| `curves_forget_time.csv` | `model, flip_type, rate, method, setting, ft_epochs` (`setting` is `sel` for the selected run, `ep<E>` for the FT budget ablation) | `d_forget_blp_pts` (forget BLP minus the retraining model of the same seed), `time_ratio` |
| `curves_compression.csv` | `model, flip_type, rate, variant, compression, repair, p, ratio_label, recovery, recovery_view` | `test_map_pts` |
| `curves_order.csv` | `model, flip_type, rate, pipeline, method, variant, ratio_label, recovery` (`pipeline` is `RM`, `OM`, `UM` or `MU`) | `to_rm_forget_blp_pts` (forget BLP minus retrain-then-merge of the same seed and setting) |
| `curves_relapse_p.csv` | `model, flip_type, rate, method, variant, p, ratio_label` | `relapse` |
| `curves_relapse_g.csv` | `model, flip_type, rate, method, variant, design, g` | `relapse` |
| `mechanism.csv` (one row per model, seed, method, p) | | `removed_update_share`, `relapse` |

Method codes are `ft`, `neggrad_plus`, `scrub`, `ssd` (labels FT, NegGrad+, SCRUB, SSD, as in `nmu.analysis.tables.METHOD_LABEL`). Variant codes look like `fold-ar`, `fold-calib`, `nm_silu-calib`, `bn_prune-calib`. Check the real code values in `src/nmu/analysis/collect.py` and `tables.py`, and keep one label map in the theme file.

## Figures to make

| Script | What it shows | Input | Width |
|---|---|---|---|
| `figures/fig_side_by_side.R` | RQ1. Forgetting gap to retraining (`d_forget_blp_pts`, y) against time ratio (`time_ratio`, log x), `setting == "sel"`, with 95% intervals as error bars on both axes. Colour: method. Shape: model. Facets: flip type (rate 10%). Dashed line at y = 0. | `curves_forget_time.csv` | 3.5 |
| `figures/fig_compression.R` | RQ1. Test mAP50-95 against p for Fold-AR, Fold-calib, NM-SiLU and BN-scale pruning, compressed original models, no group-size design, whole model. Line type: without and with recovery fine-tune (retain view). Ribbons or error bars for the interval. Facets: model. Print which other variants were left out. | `curves_compression.csv` | 7.16 |
| `figures/fig_order.R` | RQ2. Dumbbell plot of `to_rm_forget_blp_pts` for UM and MU, one row per unlearning method, Fold-AR, with recovery. Dashed line at 0 (retrain-then-merge). Facets: ratio label (mild, strong) by model. | `curves_order.csv` | 7.16 |
| `figures/fig_relapse.R` | RQ3. Two panels side by side: (a) relapse against p, one line per unlearning method, Fold-AR, with intervals; (b) relapse against group size g, Fold-AR. Facets inside each panel: model. | `curves_relapse_p.csv`, `curves_relapse_g.csv` | 7.16 |
| `figures/fig_mechanism.R` | H3.3. Relapse against removed-update share, one point per row, colour by method, shape by model. No fitted line, no ρ in the image (ρ and its interval are in `hypotheses.csv` and go in the paper text). | `mechanism.csv` | 3.5 |
| `figures/theme_nmu.R` | Shared theme, palette, label maps, input reading with column checks, the empty-data rule, and the save helper. Sourced by every script. | | |

## Review focus (failure modes no one asked about, but a user will hit)

1. A method gets another colour in another figure. Keep one named palette vector in `theme_nmu.R` and use `scale_*_manual(values = ..., limits = ...)` with fixed limits, so a missing method does not shift the colours.
2. The legend lands inside the plot when facets leave space. Force `legend.position = "bottom"` and a horizontal layout in the theme.
3. Fonts silently fall back to a default font. Check with `pdffonts` that every PDF embeds Liberation Serif and nothing else.
4. A CSV column is renamed in M09 and a script draws nothing. Each script checks that its columns exist and stops with a clear message (non-zero exit). Missing columns are an error. Missing rows are not (see the empty-data rule).
5. Missing seeds or methods produce half-empty facets without warning. Print what is missing.
6. `readr` guesses a column type from empty rows and turns `ratio_label` or `variant` into logical. Give explicit column types.

## Tasks

### Task 1: environment and theme

**Files:** create `figures/pixi.toml`, `figures/pixi.lock`, `figures/theme_nmu.R`, `tests/test_figures_env.py`.

- [ ] Step 1: test: `pixi run --manifest-path figures/pixi.toml Rscript -e 'library(ggplot2); library(ggrepel); library(readr); library(dplyr); library(tidyr); library(scales)'` exits 0, and the root `pixi.toml` and `pixi.lock` are unchanged against `HEAD` (`git diff --quiet`).
- [ ] Step 2: run it and see it fail. Step 3: add the environment and the theme. Step 4: run it and see it pass. Step 5: commit.

### Task 2: the figures

**Files:** the five scripts, `tests/fixtures/figures/` (small synthetic CSV files with the exact M09 columns, 2 models, all methods, 3 seeds where per-seed), `tests/test_figures.py`.

- [ ] Step 1: tests:
  - Each script runs on the fixtures (`NMU_RESULTS_DIR` set to the fixture folder, `NMU_FIGURES_OUT` to a temporary folder) and writes one PDF of the right width (read the page size with `pdfinfo`, within 0.01 inch).
  - `pdffonts` lists only Liberation Serif variants, all embedded.
  - Each script stops with a non-zero exit and a clear message when a needed column is missing.
  - Each script exits 0, prints "no data yet" and writes no PDF on header-only CSV files.
  - The same method has the same colour in every figure (check the palette object in R, not the PDF).
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Then render each fixture PDF to PNG (`pdftoppm -png -r 150`, in a temporary folder) and look at every image yourself: legend below the axis, no title, nothing overlapping, readable at the given width. Step 5: commit (scripts, fixtures, tests, and any PDF built from the real `results/` files; today that is probably none).

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q tests/test_figures_env.py tests/test_figures.py
pixi run --manifest-path figures/pixi.toml figures
for f in figures/*.pdf; do [ -e "$f" ] && pdffonts "$f" | tail -n +3 | awk '{print $1}' ; done | sort -u   # only LiberationSerif variants (empty while no real figure exists)
git diff --quiet HEAD -- pixi.toml pixi.lock && echo "root manifest unchanged"
pixi run lint
git status --short          # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Never write the data-root path into a tracked file.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.
- The parent session is "NeuronMerging parent session". You may message it with a design question if you are blocked.
- `results/STATE.md` is written by the queue and is not tracked. Leave it alone. Do not regenerate the M09 CSV files.

## Closing step

1. Write `docs/modules/M10_report.md`: the figure list with widths and inputs, the pinned R packages, a PNG check note per figure (what you looked at), the full output of every acceptance test, and open issues.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed. Do not end a turn while background tests still run.
