# M10 fix 1: recovery view of the compression figure

You are a **child session**. You fix one small problem, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The problem

`figures/fig_compression.R` draws the recovered series only from rows with `recovery_view == "retain"`. Block B (RQ1, the compression side by side) does its recovery fine-tune on **each model's own training view**, bad labels included, because the owner in RQ1 does not know about the bad data (`configs/experiments/B.yaml`, the comment above the recovery points). M09 writes those rows with `recovery_view == "own"` (`src/nmu/analysis/collect.py`, the line that sets `recovery_view`). So for the compressed original models of block B, the figure would never show a recovered point. Only the ratio-rule runs (retraining models, retain view) would pass the filter.

The paper caption repeats the error: `paper/sections/floats.tex`, Fig. 1, says "after the recovery fine-tune on the retain set".

The parent's M10 prompt caused this ("with recovery fine-tune (retain view)"). It is not the M10 child's fault.

## What to change

1. `figures/fig_compression.R`: the recovered series is `recovery_view == "own"`. Rename the level `retain` to `own`, with the legend label "Own data" (two words at most, figure rules in `docs/modules/M10_report.md`). Rows with `recovery_view == "retain"` are left out and printed, like the other left-out rows. Keep the line types, shapes and colours as they are.
2. The fixtures in `tests/fixtures/figures/curves_compression.csv`: the recovered rows of compressed original models use `own`. Keep a few `retain` rows so the left-out report is tested.
3. `tests/test_figures.py`: add a test that a fixture with only `own` recovered rows draws the recovered series (the built plot has both line types), and that `retain` rows are reported as left out.
4. `paper/sections/floats.tex`, the Fig. 1 caption: "after the recovery fine-tune on the model's own training data". Keep it short. Then run `bash scripts/build_paper.sh` and commit the changed `paper/main.pdf` (and `paper/generated/` if it changed).
5. Update the table rows and caption notes about this in `docs/modules/M10_report.md` (one short "Fix 1" note), and the matching open-issue row in `docs/modules/M11a_report.md` (mark it fixed by M10 fix 1).

Do not touch anything else. Do not change `src/`, `scripts/` `configs/`, the root `pixi.toml` or `pixi.lock`, the `results/*.csv` files, or `private/`. The queue runs and imports the working tree.

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q tests/test_figures_env.py tests/test_figures.py tests/test_paper_numbers.py tests/test_paper_check.py
pixi run --manifest-path figures/pixi.toml figures
bash scripts/build_paper.sh
git diff --quiet HEAD -- pixi.toml pixi.lock && echo "root manifest unchanged"
pixi run lint
git status --short          # must be empty
```

Then render the fixture compression figure to PNG (`NMU_RESULTS_DIR=tests/fixtures/figures NMU_FIGURES_OUT=<temporary folder>`, then `pdftoppm -png -r 150`) and look at it: both line types visible, the legend reads "None" and "Own data", nothing overlaps.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.

## Closing step

1. Write `docs/modules/M10_fix1_report.md`: what changed, the full output of every acceptance test, and what the PNG check showed.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed.
