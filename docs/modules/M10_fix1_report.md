# M10 fix 1 report: recovery view of the compression figure

The compression figure now draws the recovery of block B. Block B recovers each original model on its own training data, so the recovered series is `recovery_view == "own"`. Rows with the retain view are left out and printed. Every acceptance test passes. Nothing was pushed.

## What changed

| File | Change |
|---|---|
| `figures/fig_compression.R` | The recovered series is `own`, legend label "Own data". `retain` rows are reported as "left out (recovery view is not own)". Line types, shapes and colours are the same. Header comment says why. |
| `tests/fixtures/figures/curves_compression.csv` | Recovered rows of the compressed original models use `own` (now 3 seeds). 6 `retain` rows are kept (YOLO11n, class confusion 10%) so the left-out report is tested. 30 other `retain` rows are gone. |
| `tests/test_figures.py` | New `test_compression_draws_own_view_recovery`: with only `own` recovered rows, the built plot has both line types (`solid` and `22`) and the legend reads "None", "Own data". New `test_compression_reports_retain_view_rows`: the left-out line names `recovery_view=retain`, not `own`. The old left-out test now looks for `recovery_view=retain`. |
| `paper/sections/floats.tex` | Fig. 1 caption: "after the recovery fine-tune on the model's own training data". |
| `paper/main.pdf` | Rebuilt. `paper/generated/` did not change. |
| `docs/modules/M10_report.md` | Fix 1 notes in the figure table, the caption notes, decision 2 and the test count. |
| `docs/modules/M11a_report.md` | The "Recovery data" row is marked fixed by M10 fix 1. |

The new line-type test was run against the old script on the same own-only data. It drew only `solid`, so the test fails on the old code.

`paper/sections/method.tex` still says the orders recover "on the retain set". That is right for RQ2 (block C), so it was not changed.

## Acceptance tests

```
$ pixi run test
508 passed, 1 skipped, 104 deselected, 21 warnings in 305.59s (0:05:05)
```

The 21 warnings are the known `fork()` deprecation warnings from `test_compress_baselines.py` and `test_fold.py`.

```
$ pixi run pytest -q tests/test_figures_env.py tests/test_figures.py tests/test_paper_numbers.py tests/test_paper_check.py
........................................................................ [ 85%]
............                                                             [100%]
84 passed in 51.33s
```

```
$ pixi run --manifest-path figures/pixi.toml figures
✨ Pixi task (figures): Rscript figures/make_all.R
fig_compression: no data yet, skipped (no test_map_pts row for Fold-AR, Fold-calib, NM-SiLU or BN-scale pruning)
fig_mechanism: no data yet, skipped (no row with both removed_update_share and relapse)
fig_order: no data yet, skipped (no UM or MU row of to_rm_forget_blp_pts for Fold-AR with recovery)
fig_relapse: no data yet, skipped (no Fold-AR relapse row in curves_relapse_p.csv or curves_relapse_g.csv)
fig_side_by_side: no data yet, skipped (no selected run at rate 10% with both d_forget_blp_pts and time_ratio)
figures: 5 script(s) finished
```

```
$ bash scripts/build_paper.sh
...
PASS semicolons
PASS sentence length
PASS abbreviations
PASS title
PASS abstract
PASS typed numbers
PASS pages
PASS fonts
PASS abbreviations (PDF)
PASS latex log
paper_check (draft): 10 passed, 0 failed
```

```
$ git diff --quiet HEAD -- pixi.toml pixi.lock && echo "root manifest unchanged"
root manifest unchanged
```

```
$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
```

```
$ git status --short
```

Empty after the fix commit, also after a second `build_paper.sh` run (the PDF build gives the same bytes).

## PNG check

Run: `NMU_RESULTS_DIR=tests/fixtures/figures NMU_FIGURES_OUT=<scratch folder>`, then `pdftoppm -png -r 150`. The script printed:

```
fig_compression: left out (the figure shows class confusion at 10% only): flip_type=uniform rate=10
fig_compression: left out (not one of the four compressions): variant=fold-none; variant=nm_vanilla-calib
fig_compression: left out (recovery view is not own): recovery_view=retain
fig_compression: wrote .../fig_compression.pdf (7.16 x 2.60 in)
```

What the PNG showed:

- Both line types are visible. YOLOv8n has dashed own-data lines from 20% to 50%. YOLO11n has white-centred recovered points at 30% (one ratio only, so no dashed line there).
- The legend reads "Compression: Fold-AR, Fold-calib, NM-SiLU, BN-scale pruning" and "Recovery: None, Own data".
- Nothing overlaps or is clipped. The small sideways shifts keep the recovered and unrecovered points apart.
