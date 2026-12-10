# M09 report: result tables and statistics

The analysis code is ready. It reads every finished run on the data disk, lists what is still missing, and writes the result tables and the pre-registered statistics. Today only block T has results, so every hypothesis is `inconclusive` and most tables are empty. The same commands give the full tables when the queue is done. Every acceptance test passes (output at the end). Nothing was pushed.

## What was built

| File | Content |
|---|---|
| `src/nmu/analysis/__init__.py` | Package and the shared rules |
| `src/nmu/analysis/collect.py` | ID parser (T, A, K, U and L IDs into columns), read-only scan of the data root, tidy table, expected jobs and their outputs, missing jobs, read-only queue access |
| `src/nmu/analysis/stats.py` | t-interval, paired t-test, TOST, Holm, margin rule, Spearman with a seed-level bootstrap, hierarchical bootstrap, BLP and mAP image-level replicates, relapse |
| `src/nmu/analysis/tables.py` | Headline tables, hypotheses, relapse, mechanism, curves, single-model intervals |
| `scripts/collect_results.py` | Writes `results/tidy_runs.csv` and `results/missing.csv` |
| `scripts/make_tables.py` | Writes every other CSV file from `tidy_runs.csv` |
| `tests/analysis_tree.py` | A fake results tree (hand-written `metrics.json`, `run_log.json`, `boxes.npz`, projection CSV) |
| `tests/test_collect.py`, `tests/test_stats.py`, `tests/test_tables.py` | 11, 10 and 8 tests |
| `.gitignore` | `results/.cache/` (cache of the mAP bootstrap) |

Nothing that queue jobs import was changed.

## Output files (`results/`)

| File | Content | Rows now |
|---|---|---:|
| `tidy_runs.csv` | One row per finished model and evaluation. IDs parsed into block, model, flip type, rate, seed, method, compression, p, mild or strong, design, region, pipeline, recovery. Every metric (shares in points, `*_pts`), wall time, energy, method time, time and energy ratios. Paths are relative to the data root. | 68 |
| `missing.csv` | Every expected job whose outputs are not all finished, with its queue state, done and total outputs, the first missing output and the reason | 1,459 |
| `headline_yolov8n.csv`, `headline_yolo11n.csv` | Spec Section 11 table: 14 rows (original, retraining, 4 methods, 3 compressions at mild and strong, INT8, INT4), mean, 95% interval and n per cell | 14 each |
| `hypotheses.csv` | 9 `hypothesis` rows (H1.1 to H3.4) with the decision, 74 `component` rows and 20 `secondary` rows | 103 |
| `relapse.csv` | Relapse per model, flip set, method, compression, p (or design, region), seed | 0 |
| `mechanism.csv` | Removed-update share and relapse per (model, seed, method, p), for H3.3 | 0 |
| `curves_compression.csv`, `curves_design.csv`, `curves_region.csv`, `curves_relapse_p.csv`, `curves_relapse_g.csv`, `curves_forget_time.csv`, `curves_order.csv` | Figure inputs in long format: group columns, then `metric`, `mean`, `ci_low`, `ci_high`, `n` | 0 |
| `single_model_ci.csv` | Image-level bootstrap interval of test mAP per headline model (only with `--map-bootstrap`) | 0 |

**Still missing:** 1,459 of 1,526 expected jobs (about 339 estimated GPU-hours). One block T training is running. All of blocks A, B, C, D and L wait.

Today the headline tables hold only the time ratio of the original and retraining models (for example YOLO11n original: 1.04, 95% interval 0.92 to 1.16, 5 seeds).

## How it works

**Collection.** The scan reads `runs/T/`, `checkpoints/A/`, `checkpoints/K/`, `checkpoints/U/` and `checkpoints/L/`. A folder counts only with `DONE`. A limited evaluation (`eval_limit`) is skipped. The ID that a folder records about itself (`run_log.json`, `unlearn.json`, `report.json`, `pipeline.json`) wins over its name. The data root is never written: paths are built from `NM_DATA_ROOT` without the `mkdir` of `nmu.paths`.

**Expected jobs.** `nmu.queue.blocks.load_block` builds all six blocks. For every job the code knows what it writes (by script and arguments): a `DONE` file, a section of `configs/unlearn/<model>-<type>.yaml` (tuning) or an entry of `ratios.yaml` (ratio rule). A job that needs mild or strong before the ratio rule ran is listed with the reason "mild of yolov8n is not decided yet". The same map gives the block of each compressed model (`B;D` for shared jobs).

**Queue.** The SQLite file is opened with `mode=ro`, and `QueueStore.list()` reads it. The `QueueStore` constructor is skipped on purpose: it runs `CREATE TABLE IF NOT EXISTS`, which is a write. A test checks that the file bytes do not change.

**Time and energy.** Method time is every step after training: unlearning for A, compression plus recovery for K, unlearning plus compression for K of an A model, and the whole chain for M→U. Training rows use their own training time. Ratios divide by the retraining run of the same model, rate and seed. Compression runs on the CPU and logs no GPU energy, so its energy stays NaN (never zero).

## Decisions I made (please check)

1. **Models are not pooled.** Each test runs per model (5 seeds at the headline). A hypothesis row combines its components with a fixed rule, written in its `setting` column: H1.1 "at least one method per model, then both models", H3.1 "at least 2 of 4 methods per model, then both models", all others "all components".
2. **Decisions.** `inconclusive` while a component has fewer complete seed pairs than planned (5 at the headline, 3 for H1.3). Tests: `supported` when the Holm-adjusted p is below 0.05, else `not supported`. Interval-only hypotheses: H1.4 and H3.4 (INT8) are `supported` when the interval lies inside ±BLP margin, `not supported` when it lies wholly outside. H3.4 (INT4) needs the interval above 0. H3.2 and H3.3 need ρ > 0 with the interval above 0.
3. **Holm families** are the planned ones: RQ1 has 26 components (8 for H1.1, 8 for H1.2, 6 + 4 for H1.3), RQ2 8, RQ3 8. A planned test without a p-value counts as p = 1, so a partial family is never corrected less than the full one.
4. **H1.1.** TOST on test mAP against retraining, plus a mean per-seed time ratio of at most 0.10 (a condition, not a test).
5. **H1.2.** One-sided t-test that ΔBLP is above the BLP margin (2 points, or twice the seed SD by the margin rule).
6. **H1.3.** No fine-tune: one-sided paired t-test Fold-AR > BN-scale pruning at p = 0.2, 0.3, 0.5. After recovery (mild and strong, own training data): TOST with the mAP margin.
7. **H2.** Per seed `d = |BLP(U→M) − BLP(R→M)| − |BLP(M→U) − BLP(R→M)|`, one-sided t-test d > 0, plus TOST on test mAP of M→U minus U→M. The component p-value is the larger of the two (intersection-union test). Primary: Fold-AR, strong, with recovery. Secondary rows (no Holm): mild, no recovery, and NM-SiLU at strong.
8. **H3.4** uses the mean relapse over the 4 methods per seed.
9. **Margins** are per model, from the 5 headline retraining models. mAP: SD of the evaluation `val_map`, and while any seed lacks it, the final training validation mAP (today: SD 0.40 for YOLOv8n and 0.25 for YOLO11n, so the margin stays 1.0). BLP: SD of the retraining models' forget-set BLP (there is no validation BLP). The `margin_rule` column says which rule and source applied.
10. **Normalised residue** before and after compression both divide by `F(θ_o) − F(θ_r)`, and only where that gap is at least 5 points.
11. **Relapse** is computed for every compressed unlearned model that has a compressed retraining twin with the same ID suffix: sweeps, INT8 and INT4, designs, regions, rates 5% and 20%, and block C U→M with recovery (flag `recovery`).
12. **Efficiency cells** come from block L. NM-SiLU and BN-scale pruning use the Fold-AR architecture at the same ratio (same widths, block L's own rule). The `efficiency_arch` column names it. Unlearned and retraining models use the unmerged architecture.
13. **Retraining agreement** stays missing. The spec table shows 1.0, but no file measures it.
14. **Hierarchical bootstrap.** Per seed, 1,000 image-level replicates (the same resampled images for every model of that seed, so differences stay paired), then 10,000 draws of seeds with replacement, fixed seed 0. BLP quantities get it by default (fast). Test mAP needs Ultralytics' AP per replicate (about 0.15 s each), so it runs only with `make_tables.py --map-bootstrap`. Its replicates are cached in `results/.cache/` (ignored). The first full run needs about 110 replicate sets, so about 4 to 5 hours on the CPU. The single-model intervals come from the same replicates.
15. **Duplicates.** The key is (model ID, evaluation). The newest `DONE` wins, and the other copy is logged.

## Review focus

1. **Pairing by position.** Every pair is an explicit join on (model, flip type, rate, seed). Incomplete pairs are dropped with a log line naming the missing part. Test: `test_pairs_by_seed_not_position` removes seed 1 from one side and seed 3 from the other.
2. **Points versus fractions.** Every share is multiplied by 100 once, at collection, and its column ends in `_pts`. AUC and F1 stay in [0, 1]. Test: `test_shares_in_points`.
3. **Runs that finished twice.** Newest kept, logged. Test: `test_duplicates_keep_newest`.
4. **TOST with tiny variance.** Every row shows the t-interval and the hierarchical-bootstrap interval next to the decision. The fake tree shows the case: a constant −0.5 point difference gives TOST p = 0, and the row shows the interval [−0.5, −0.5] with n = 5.
5. **No choice from the test set.** The module only reports. The margins use validation and forget-set numbers, never test numbers.

## Tests

| File | Tests |
|---|---|
| `test_collect.py` | ID parsing, IDs into columns, shares in points, duplicates, skipped folders, ratios against the matching retraining run, missing jobs (with and without mild and strong), read-only queue, no absolute path, blocks of shared models |
| `test_stats.py` | The six tests of the prompt (`test_t_interval`, `test_tost`, `test_holm`, `test_spearman_ci`, `test_relapse`, `test_hier_bootstrap`), plus the paired t-test, the margin rule, BLP counts and `map_pool` against `bootstrap_map` |
| `test_tables.py` | Headline columns and rows, hypotheses (one row each, decisions, Holm family of 26), relapse and mechanism values, curve columns, pairing by seed, decision rules, no absolute path, both scripts end to end on a fake data root |

Test order: the code was written before most tests, so most tests were not seen failing first. The first runs did catch real bugs: a regular-expression error in the ID patterns, the compressed retraining models missing their flip type (so relapse was empty), pandas reading empty text columns as numbers, and the headline time ratio missing for models without an evaluation.

## Acceptance output

All four commands exit with 0. Run on 2026-12-10 on the real data root, read-only.

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
.......................................s................................ [ 17%]
........................................................................ [ 34%]
........................................................................ [ 51%]
........................................................................ [ 68%]
........................................................................ [ 85%]
...............................................................          [100%]
=============================== warnings summary ===============================
tests/test_compress_baselines.py: 9 warnings
tests/test_fold.py: 12 warnings
  .pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1356799) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
422 passed, 1 skipped, 104 deselected, 21 warnings in 268.51s (0:04:28)
(exit 0)

$ pixi run pytest -q tests/test_collect.py tests/test_stats.py tests/test_tables.py
.............................                                            [100%]
29 passed in 9.42s
(exit 0)

$ pixi run python scripts/collect_results.py && pixi run python scripts/make_tables.py
tidy_runs.csv: 68 rows, 68 models
missing.csv: 1459 of 1526 expected jobs not finished (339.1 estimated GPU-hours)
  A    waiting       286
  B    waiting       128
  B;D  waiting       78
  C    waiting       500
  D    waiting       424
  L    waiting       42
  T    running       1
headline_yolov8n.csv: 14 rows
headline_yolo11n.csv: 14 rows
hypotheses.csv: 103 rows
relapse.csv: 0 rows
mechanism.csv: 0 rows
curves_compression.csv: 0 rows
curves_design.csv: 0 rows
curves_region.csv: 0 rows
curves_relapse_p.csv: 0 rows
curves_relapse_g.csv: 0 rows
curves_forget_time.csv: 0 rows
curves_order.csv: 0 rows
single_model_ci.csv: 0 rows
  H1.1  inconclusive
  H1.2  inconclusive
  H1.3  inconclusive
  H1.4  inconclusive
  H2    inconclusive
  H3.1  inconclusive
  H3.2  inconclusive
  H3.3  inconclusive
  H3.4  inconclusive
(exit 0)

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
(exit 0)

$ git status --short
(empty after the last commit)
```

## Open issues

1. **mAP bootstrap is opt-in** (decision 14). Run `pixi run python scripts/make_tables.py --map-bootstrap` once the results are complete. Without it, `hb_low` and `hb_high` stay empty for the mAP rows (H1.1, H1.3), and `single_model_ci.csv` stays empty.
2. **Natural and forced class pairs** (spec 7.2) are not split in these tables. That needs per-class BLP from `boxes.npz`. It can be added for M10 or M11.
3. **`finished`** in `tidy_runs.csv` is the time of each `DONE` file (seconds since 1970). It decides which duplicate wins.
4. **The E1 run** `T-yolov8n-clean_s0-e50` is collected as a block T row. No table reads clean models.
5. **When mild equals strong**, a point gets the label `mild,strong`, and both headline rows use it.
