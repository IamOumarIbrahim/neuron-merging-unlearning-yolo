Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort high
```

---

# M09: result tables and statistics

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. Seeds: 5 for the headline setting (class-confusion, 10%), 3 elsewhere.
3. Three questions with pre-registered hypotheses H1.1 to H3.4: spec Section 4. Statistics plan: spec Section 12. Relapse: spec Section 9.8.
4. Design: `docs/STUDY_SPEC.md` (read Sections 4, 9.8, 11, 12 and 13 carefully). Plan: `docs/PLAN.md`. Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

Read these reports in `docs/modules/` first: M04, M05, M07, M08, M08b-1, M08b-2 (and M06b for the projection report). They describe every folder and key. In short:

| What | Where (under the data root, resolve with `nmu.paths`) | Job ID |
|---|---|---|
| Trained models (block T) | `runs_dir()/T/T-<m>-<view>-e100/`: `run_log.json` (wall time, GPU energy), `metrics.json`, `DONE`. Block A's evaluations of them: `eval-<flip id>/` or `eval-clean/` with `metrics.json`, `test_stats.npz`, `boxes.npz`, `DONE`. | `T-...`, `A-...-eval-orig`, `-eval-retrain`, `-eval` |
| Unlearned models (block A) | `ckpt_dir()/A/<run id>/` (M07 job format, `DONE` last) | `A-<m>-<flip>-<method>-sel`, `A-<m>-<flip>-ft-ep<E>` |
| Compressed models and points (blocks B, C, D) | `ckpt_dir()/K/<K id>/`: `report.json`, `eval-<flip id>/`. Ratio rule: `configs/experiments/ratios.yaml` and `ckpt_dir()/B/ratio-rule/`. | `K-<source>-<method>-<repair>-p<PP>[...]`, parsers in `nmu.pipelines.ids` |
| Merge-then-unlearn models (block C) | `ckpt_dir()/U/U-<method>-<K id>/` | `U-...` |
| Projection report (H3.3) | `ckpt_dir()/D/projection/<unit>.csv` | `D-<unit>-projection` |
| Efficiency and latency (block L) | `ckpt_dir()/L/<id>/` | `L-...` |

Agreement keys: `agree_f1_raw` is always against the plain retraining model, `agree_f1` against the compressed retraining model of the same setting (blocks C and D, mild and strong only). M05's `nmu.eval` has a bootstrap helper (`bootstrap_map`) and documents the layout of `test_stats.npz` and `boxes.npz`: reuse them, do not write a second mAP code.

The expected jobs come from the block generators: `nmu.queue.blocks.load_block("configs/experiments/<X>.yaml")` for X in T, A, B, C, D, L. The live queue database (read-only, through `nmu.queue.store`) says which jobs are done, waiting or failed.

**The queue runs now.** Block T is finishing, then about 14 days of blocks A, B, C, D and L. Most results do not exist yet. Your code must work on what exists today and on the full set later: every missing value is reported as missing, never filled.

**Queue jobs import the code in this working tree.** Never edit `src/nmu/eval/`, `src/nmu/unlearn/`, `src/nmu/compress/`, `src/nmu/pipelines/`, `src/nmu/queue/`, `src/nmu/train.py`, `src/nmu/runlog.py`, `src/nmu/paths.py`, `src/nmu/flips.py`, `src/nmu/views.py`, `src/nmu/data/`, `configs/`, or any script that queue jobs run (`train.py`, `evaluate.py`, `unlearn.py`, `unlearn_tune.py`, `pipeline_*.py`, `jobqueue.py`). You may import from them. Work in a new package `src/nmu/analysis/`, new scripts and tests. Never change `pixi.toml` or `pixi.lock` (scipy, pandas and numpy are installed). Never add to, stop or pause the queue.

## Your task

Turn all logged runs into small tidy tables and compute every statistic of spec Section 12 for every hypothesis of spec Section 4. Write the tables that the paper and the R figures use. Never invent a number: every value comes from a file on disk, and missing runs are reported as missing.

**Out of scope:** figures (M10), paper text (M11), any new training or evaluation.

## Fixed decisions (spec Section 12, do not change)

| Item | Rule |
|---|---|
| Unit of replication | Seed. Methods are compared with the retraining model of the **same** model, rate and seed (paired). |
| Interval | Mean of per-seed differences with a 95% t-interval (df = seeds − 1) |
| Robustness interval | Hierarchical bootstrap, 10,000 resamples: resample seeds with replacement, then resample test images with replacement within each seed (from `test_stats.npz` and `boxes.npz`). Fixed seed 0. |
| Single-model interval | Image-level bootstrap of test mAP50-95, 1,000 resamples |
| Equivalence | TOST at α = 0.05 with margins ±1.0 mAP50-95 point and ±2 BLP points. Margin rule: if the retraining models' seed-to-seed standard deviation of validation mAP50-95 (or of BLP) is larger than the margin, that margin becomes twice that standard deviation. Report which margin was used. |
| Primary tests | The hypotheses marked as tests in spec Section 4. Holm–Bonferroni inside each research question's primary family (RQ1: H1.1, H1.2, H1.3; RQ2: H2; RQ3: H3.1 over the 4 methods). |
| Trends | Spearman correlation, seed-level bootstrap interval (H3.2, H3.3) |
| Exploratory | H1.4 and H3.4: intervals only, no p-values |
| Primary settings | H1.1, H1.2: the 4 methods' block A runs at the headline setting, 5 seeds per model. H1.3: `fold` repair `ar` against `bn_prune` repair `calib`, block B sweeps at p = 0.2, 0.3, 0.5 (no fine-tune), and block B recovery runs at mild and strong. H1.4: `fold` `ar` sweeps of the original models against the original models. H2: block C, `fold` `ar`, strong ratio, with recovery, per unlearning method (Holm over the 4 methods), mild and without recovery as secondary rows. H3.1: block D, `fold` `ar`, strong ratio, no recovery. H3.2: block D sweeps over p (`fold` `ar`) and over g (G1). H3.3: removed-update share from the projection CSVs joined with relapse on (model, seed, method, p). Write the setting of each row into `hypotheses.csv`. |
| Relapse | Spec 9.8: `G_U = F(U(θ_o)) − F(θ_r)`, `G_UC = F(C(U(θ_o))) − F(C(θ_r))`, `R = G_UC − G_U`, F = `forget_blp`, in percentage points. Normalised residue only where `F(θ_o) − F(θ_r) ≥ 5` points. |
| Time and energy ratios | Method wall time (energy) divided by the retraining wall time (energy) of the same model, rate and seed |

## Outputs (small CSV files in `results/`, tracked)

| File | Content |
|---|---|
| `results/tidy_runs.csv` | One row per finished run or model: block, model, flip type, rate, seed, method, compression, p, repair, design, region, pipeline, recovery flag, every metric, wall time, energy, ratios |
| `results/missing.csv` | Every expected job (from the block generators) without a finished output |
| `results/headline_<model>.csv` | The team's results table (spec Section 11) for the headline setting: mean and 95% interval per cell |
| `results/hypotheses.csv` | One row per hypothesis: estimate, interval, test, p-value, Holm-adjusted p-value, margin used, decision (`supported`, `not supported`, `inconclusive`) |
| `results/curves_*.csv` | Inputs for the figures: mAP and BLP against p per compression method, relapse against p and g, forgetting against time ratio, region results |
| `results/relapse.csv` | Relapse per model, method, compression, p, seed |
| `results/mechanism.csv` | Removed-update share and relapse per point, for H3.3 |

## Review focus (failure modes no one asked about, but a user will hit)

1. Pairing by position instead of by seed: if one seed is missing for one method, everything shifts. Join on (model, flip type, rate, seed) explicitly, and drop incomplete pairs with a log line.
2. Percentage points versus fractions: BLP is stored as a share in [0, 1]. Report points (× 100) in all outputs, consistently.
3. A run that finished twice (for example re-run after a crash) appears twice. Keep the newest, and log duplicates.
4. TOST with 3 seeds and a tiny variance can claim equivalence too easily. Report the interval next to every decision.
5. The test set must never drive a choice. This module only reports. It must not select anything.

## Tasks

### Task 1: collection

**Files:** create `src/nmu/analysis/__init__.py`, `collect.py`, `scripts/collect_results.py`, `tests/test_collect.py`.

- [ ] Step 1: tests on a fake results tree in a temporary folder (hand-written `metrics.json` and `run_log.json` files): IDs are parsed into the right columns, duplicates keep the newest, missing jobs are listed, ratios use the matching retraining run.
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

### Task 2: statistics

**Files:** create `src/nmu/analysis/stats.py`, `tests/test_stats.py`.

- [ ] Step 1: tests with known answers:
  - `test_t_interval`: differences `[1, 2, 3]` give mean 2 and the half-width `4.303 × 1/sqrt(3)` (df = 2).
  - `test_tost`: a textbook example with a known decision, and a case at the margin.
  - `test_holm`: p-values `[0.01, 0.04, 0.03]` give adjusted `[0.03, 0.06, 0.06]`.
  - `test_spearman_ci`: a perfectly monotone synthetic set gives ρ = 1 and an interval that excludes 0.
  - `test_relapse`: hand-made F values give the right `G_U`, `G_UC` and `R`, and the normalised residue is left out when `F(θ_o) − F(θ_r) < 5` points.
  - `test_hier_bootstrap`: with zero seed-to-seed variance, the interval equals the image-level interval (within resampling error).
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

### Task 3: tables

**Files:** create `src/nmu/analysis/tables.py`, `scripts/make_tables.py`, `tests/test_tables.py`.

- [ ] Step 1: tests on the fake results tree: `headline_<model>.csv` has one row per method and the columns of spec Section 11. `hypotheses.csv` has one row per hypothesis with a decision. Every curve file has the documented columns. No output contains an absolute path.
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q tests/test_collect.py tests/test_stats.py tests/test_tables.py
pixi run python scripts/collect_results.py && pixi run python scripts/make_tables.py   # on the real results so far (read-only on the data root, CPU only)
pixi run lint
git status --short          # only the regenerated results/*.csv may differ; commit them
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Never write the data-root path into a tracked file, including the CSV files.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.
- The parent session is "NeuronMerging parent session". You may message it with a design question if you are blocked.
- `results/STATE.md` is written by the queue and is not tracked. Leave it alone.

## Closing step

1. Write `docs/modules/M09_report.md`: what you built, the list of output files, how many expected runs are still missing, the full output of every acceptance test, and open issues.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed. Do not end a turn while background tests still run.
