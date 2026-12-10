# M08b-2 report: blocks B, C, D and L for the run queue

Blocks B, C, D and L are ready to add to the queue, behind block A. Together they hold 1,172 distinct jobs and about 260 GPU-hours (about 11 days). Every acceptance test passes (output at the end). Nothing was added to the real queue. Nothing was pushed.

## What was built

| File | Content |
|---|---|
| `src/nmu/pipelines/ids.py` | Model IDs: `T-`, `A-`, the canonical compressed-model ID `K-...`, and `U-<method>-<K id>` for `M→U` models. Small parsers. No heavy imports. |
| `src/nmu/pipelines/bcdl.py` | `block_B`, `block_C`, `block_D`, `block_L(cfg) -> list[Job]`, `group_of`, and the shared job builders. Imports only `nmu.queue.store` and `ids`. |
| `src/nmu/pipelines/ratios.py` | Reads and writes `configs/experiments/ratios.yaml`. `decide()` is the mild and strong rule. |
| `src/nmu/pipelines/steps.py` | `compress_point`, `sweep`, `order_pipeline`, `ratio_rule`, `projection`, `latency`, and the test hooks of the scripts. |
| `src/nmu/pipelines/blocks.py` | Unchanged `block_A`. Gives `block_B` to `block_L` from `bcdl` on use. |
| `src/nmu/queue/blocks.py` | `BLOCKS` now has `B`, `C`, `D`, `L` (imported on use, no circular import). `group_of` for the dry run. |
| `scripts/pipeline_compress.py`, `pipeline_order.py`, `pipeline_ratio_rule.py`, `pipeline_projection.py`, `pipeline_latency.py` | Thin wrappers, one per step. Arguments are IDs and numbers. |
| `configs/experiments/B.yaml`, `C.yaml`, `D.yaml`, `L.yaml` | What each block runs, priorities and unit costs in GPU-hours |
| `tests/test_pipeline_bcdl.py` | 65 fast tests |
| `tests/test_pipeline_steps.py` | 8 slow tests (5 use the GPU) |

Nothing in `src/nmu/eval/`, `src/nmu/unlearn/`, `src/nmu/compress/`, the queue runner or the block A scripts was changed.

## How a job works

Every model has an ID. A compressed model is `K-<source>-<method>-<repair>-p<PP>[-G1g5][-<region>][-rec-<view>]` (`K-<source>-int8` for quantization). Its folder is `ckpt_dir()/K/<id>/`. Every block uses the same ID for the same model, so a model is made once.

| Job | ID | What it does |
|---|---|---|
| Ratio rule | `B-<m>-ratio-rule` | 5 R→M models with recovery, validation mAP, writes `ratios.yaml` |
| Ratio sweep | `S-<flip>-<source>-<variant>` | One source and one variant, the 5 ratios (quantization: 1 point) |
| Mild and strong | `S-<flip>-<source>-<variant>-ms` | Block D rates 5% and 20% |
| Designs and regions | `G-<flip>-<source>` | Fold-AR at strong: G1 and G2 with g = 2, 5, 10, 20, 50, and 3 regions (13 points) |
| Recovery | `B-rec-<source>-<variant>-<mild or strong>` | Compress, recover on the training view, evaluate |
| Order pipeline | `C-<RM, UM, MU or OM>-<unit>-<variant>-<ratio>[-rec][-<method>]` | One block C pipeline |
| Projection | `D-<unit>-projection` | CSV of the H3.3 projection report |
| Efficiency | `L-<m>-<architecture>` | Parameters, FLOPs, size, GPU and CPU latency |

A point is finished only when `DONE` exists. Files are written to a temporary name and renamed, and `DONE` comes last. A folder without `DONE` is cleaned and made again. A rerun of a sweep skips finished points.

Point folder: `model.pt` (only at mild and strong, for block C models and recovery results), `report.json` (compression report), `DONE`, and `eval-<flip id>/` with `metrics.json`, `test_stats.npz`, `boxes.npz`, `DONE`. An evaluation folder that holds other settings (parts, references, limit) is an error, never a silent reuse.

## Decisions I made (please check)

1. **Agreement keys.** `agree_f1_raw` is always the agreement with the plain retraining model. `agree_f1` is the agreement with the compressed retraining model of the same setting. It exists only where blocks C and D need it (mild and strong). For the compressed retraining model itself it is 1.0, with no pass. So block B's agreement is `agree_f1_raw`. One rule everywhere means a shared point has one meaning. `metrics.json` also names both reference IDs (`refs`).
2. **Repair of NM-SiLU and BN-scale pruning: `calib`.** The prompt names no repair for them. Fold-AR exists only for `fold`. With no repair, M06b found mAP near 0 for every method at region `all`. The spec says both use "the same repair variants as Fold", so `calib` (512 retain images) is the only data repair left. The NM ablations (`nm_vanilla`, `nm_silu_noshift`) use `calib` too. This is one word per variant in the YAML files, easy to change before the blocks are queued.
3. **Shared B and D jobs do what both blocks need.** Block D's sweeps of the class-confusion 10% originals (seeds 0 to 2) are block B's sweep jobs. So they get the full evaluation at every point (B) and the compressed retraining reference at mild and strong (D). That reference needs the compressed retraining models, so block B also sweeps those 6 retraining models (group `ref`, 36 jobs). These are the same jobs as in block D. 78 jobs are shared in total (36 sweep, 36 ref, 6 designs). The dependency test allows only same-block, T, A and ratio-rule dependencies, and this keeps it that way.
4. **INT8 and INT4 points.** In block B they get the full evaluation. In block D (not mild or strong) they get the forget part only. Their models are not saved (nobody reads them, and block L makes them again in memory).
5. **G1 IDs carry the strong ratio** (`-p50-G1g5`), although G1 ignores p. This keeps one ID format. G1 runs only at strong, so nothing is made twice.
6. **Ratio-rule output.** `ratios.yaml` gets, per model: mild, strong, the rule, the retraining model and its validation mAP, the validation mAP and drop (points) of each ratio, and the R→M model IDs. The validation scores sit in `eval-val/` of each R→M model and in `ckpt_dir()/B/ratio-rule/<m>/retrain-val/`.
7. **Block L.** 19 architectures per model (unmerged, 5 ratios, 5 G1, 5 G2, 3 regions) plus INT8 and INT4 (efficiency only). Outputs go to `ckpt_dir()/L/<K id or T id>/`. Models that are not saved in `K/` are made again in memory (Fold-AR takes 3 to 12 s).
8. **M→U models.** `U-<method>-<K id of the O→M model>`, in `ckpt_dir()/U/`, in the M07 job format plus `pipeline.json` and `eval-<flip>/`. FT's Ultralytics log folder goes to `runs/A/<U id>/`, because `nmu.unlearn` puts it there.

## Jobs, points and estimated GPU-hours

A point is one compressed model with its evaluation. Hours come from the unit costs in the YAML files, summed per job. Two of the five ratios of a sweep are counted as mild and strong.

| Block | Group | Jobs | Points | GPU-hours | Priority |
|---|---|---:|---:|---:|---:|
| B | ratio-rule | 2 | 10 | 2.00 | 10 |
| B | sweep | 72 | 264 | 20.17 | 11 |
| B | ref | 36 | 132 | 5.19 | 11 |
| B | ablation | 24 | 168 | 12.56 | 11 |
| B | recovery | 72 | 72 | 17.74 | 11 |
| B | total | 206 | 646 | 57.66 | |
| C | RM | 50 | 50 | 8.80 | 12 |
| C | OM | 50 | 50 | 9.30 | 12 |
| C | UM | 200 | 200 | 37.20 | 12 |
| C | MU | 200 | 200 | 76.00 | 12 |
| C | total | 500 | 500 | 131.30 | |
| D | sweep | 360 | 1,320 | 56.80 | 13 |
| D | designs | 60 | 780 | 19.03 | 13 |
| D | rates | 72 | 144 | 11.95 | 13 |
| D | projection | 10 | | 3.00 | 13 |
| D | total | 502 | 2,244 | 90.78 | |
| L | latency | 38 | | 1.14 | 14 |
| L | efficiency | 4 | | 0.04 | 14 |
| L | total | 42 | | 1.18 | |

Block D shares 78 jobs (20.97 GPU-hours) with block B. Adding B first, D adds 424 new jobs and 69.81 new GPU-hours. Distinct total: 1,172 jobs, about 260 GPU-hours.

Unit costs (measured next to the block A queue, batch 16, on `T-yolov8n-confusion_r10_s0-e100`):

| Item | Measured | In the YAML *h* |
|---|---|---:|
| Fold-AR compression (CPU) | 3 to 12 s | 0.003 |
| Point with full evaluation (test, forget, control, agreement) | 256 s | 0.07 + 0.003 |
| Point with the forget part only | 26 s | 0.006 + 0.003 |
| Recovery fine-tune | not measured here (prompt) | 0.17 |
| Unlearning run | not measured here (prompt) | 0.3 |
| Second agreement pass | not measured | 0.01 |

The total is about 2.5 times the spec's plan for B, C, D and L (101 GPU-hours). The large items: 200 `M→U` unlearning runs (60 h), 1,580 full evaluations (about 110 h), 262 recovery fine-tunes (45 h). Block C alone has 180 recovery fine-tunes (18 per unit). If the time is too long, the simplest cuts are in the YAML files: fewer full evaluations in block B (`full-at ms` for the sweeps), or `M→U` at one ratio only.

## Disk

| Item | Size |
|---|---|
| Saved model, YOLOv8n Fold-AR | 10.6 MB at p = 0.1, 6.3 MB at 0.3, 1.5 MB at 0.7 (YOLO11n: 9.2, 6.1, 2.2 MB) |
| Full evaluation folder | 3.7 MB (`test_stats.npz` 2.9 MB, `boxes.npz` 0.9 MB) |
| Forget-only point (no model) | 0.2 MB |
| One mild or strong point (model plus full evaluation) | about 10 MB |
| Recovery run folder (Ultralytics weights plus FP32 copy) | about 11 MB (estimate) |

Upper bound for all blocks: 1,264 saved models, 1,580 full and 1,458 short evaluations, 262 recovery runs, 200 `M→U` models: about 20 GB. The data disk has 333 GB free.

## Review focus

1. **Start too early.** Every job that reads mild or strong depends on `B-<m>-ratio-rule` (tested on every job of every block). Every job depends on the block T and block A jobs whose models it reads, and on the tuning job for `M→U`. `O→M`, `U→M` and `M→U` wait for `R→M` of the same setting (their second reference). `M→U` waits for `O→M`. In the end-to-end test the jobs were added in reverse order and still ran after their dependencies. A step that finds a missing model stops with a clear error, it does not compute it in secret.
2. **Same model, several jobs.** One canonical ID per model. Shared jobs are built by one function with the same arguments, and a test checks that every ID found in two blocks has the same command (78 shared, all B and D). Shared points between C and D (`U→M` and `O→M` without recovery at mild and strong) were checked call by call: same ID, parts, references and save flag. `test_reuse` shows a second call computes nothing (0 compressions, unlearning runs, evaluations, recoveries), and block D's sweep then reuses the `U→M` point.
3. **Killed jobs.** `test_atomic_save`: a save killed halfway leaves no `DONE` and no `model.pt`. The model ID does not resolve. A `model.pt` without `DONE` does not count and is made again. A `metrics.json` killed halfway is evaluated again.
4. **Recovery data.** Block B jobs pass `--recover-view <flip id>`. Block C passes `--recover`, and the step uses `retain_r<rate>_s<seed>`. `test_recovery_data` runs the real job commands and records the view given to `recover`. The fast tests check every block B recovery command and that no other block uses `--recover-view`.
5. **`M→U` on narrower models.** `test_order_pipelines_run` runs `M→U` with all four methods (FT, NegGrad+, SCRUB, SSD) on a Fold-AR model with recovery. All save a model that `YOLO()` loads, with the compressed parameter count. FT's Ultralytics trainer, SCRUB's teacher copy and SSD's Fisher pass all handled the narrower layers.
6. **Relapse pairs.** A test checks that every block B and D job on an unlearned model has a twin job on the retraining model of the same unit with the same points and settings, and that the unlearned job depends on it when it uses the compressed reference.
7. **Disk.** See above: about 20 GB.

## Tests

**Fast (`tests/test_pipeline_bcdl.py`, 65 tests).** Jobs and points per group. Unique IDs. Every dependency exists in the same block or is a block T, block A or ratio-rule job. No dependency cycle over B, C, D and L. Ratio-rule and model dependencies on every job. C pipelines wait for their references. Relapse pairs. Recovery views. Shared IDs have the same command (78, B and D). No path, `/home`, `/run`, `~`, `$`, `{` or `}` in any command, and the runner's `expand()` changes none. Every command parses with its script. Priorities 10 to 14. Block A's 286 jobs are byte-identical to commit `bca71b4` (SHA-256 of all IDs, commands, dependencies, hours and priorities). Registry and no circular import. The generators import neither torch nor Ultralytics. The dry run adds nothing to a temporary queue, and after adding B it reports the 78 shared D jobs as already there. The ratio rule on hand-made numbers. Same points from C and D. Latency retries while the GPU is busy, then fails with a clear message.

**Slow (`tests/test_pipeline_steps.py`, 8 tests).** A temporary data root links to the real datasets and weights. Its block T runs are the M04 smoke YOLOv8n, its block A models the smoke model with a small change. Ratios and tuned settings go to temporary files. 8 images per view, batch 8, 1 recovery epoch.

| Test | What it shows |
|---|---|
| `test_order_pipelines_run` | R→M, O→M, U→M (SSD) and M→U (all four methods) with recovery write the model, `metrics.json` and `DONE`, with both references. R→M's `agree_f1` is 1.0. The recovery log names the retain view. |
| `test_reuse` | Second calls compute nothing. Block D's sweep reuses the U→M point. |
| `test_atomic_save` | See review point 3. |
| `test_recovery_data` | See review point 4. |
| `test_ratio_rule` | Mild 0.2 and strong 0.5 from hand-made numbers, 0.1 and 0.1 when none qualifies. The R→M IDs equal block C's. A decided entry is kept. Another rule is an error. |
| `test_sweep_skips_done` | With 2 of 4 points done, only 2 are compressed. Only mild and strong keep `model.pt` and get the full evaluation. A third run does nothing. |
| `test_projection_job` | The CSV has `unit, method, p` plus the M06b columns. A rerun does not call `projection_report`. |
| `test_job_commands_run` | 11 real jobs (ratio rule, ref sweep, B sweep, recovery, D designs, R→M, O→M, M→U, projection, latency, INT8 efficiency) with small test settings appended run through a temporary queue with the real runner: all exit 0. Jobs that read the ratios started after the ratio rule finished. A second pass finishes each job in under 60 s. About 2 minutes. |

Test hooks (appended only in tests, never in queue commands): `--limit`, `--batch`, `--calib-n`, `--recover-epochs`, `--recover-batch`, `--workers`, `--unlearn-batch`, `--config-dir`, `--data`, `--hparams`, `--ratios-file` (or `NMU_RATIOS_FILE`), `--lat-runs`, `--allow-busy`. The `keep_settings` fixture checks that no test wrote `configs/unlearn/` or `configs/experiments/ratios.yaml`, and puts `.ultralytics/settings.json` back.

## Notes for the parent

- **Add order.** Add B first, then C, D, L. B's ratio-rule jobs (priority 10) run first. Adding D after B adds 424 jobs and skips the 78 shared ones.
- **`ratios.yaml` is written in the working tree** by the two ratio-rule jobs. `git status` will show it. Commit it after (it is a result). Until it exists, every other B, C, D and L job waits (dependency), except the ablation ratio sweeps, the projection jobs and the fixed-ratio block L jobs.
- **The ratio rule makes the seed 0 R→M models with recovery** for all 5 ratios. Block C reuses the two that become mild and strong.
- **Nothing is computed for block A here.** C and D read the 160 block A models and the tuned settings in `configs/unlearn/`, so they wait for block A.
- **The estimates are rough.** The 256 s and 26 s were measured next to a running block A job. Recovery and unlearning times are the prompt's numbers.

## Open issues

1. **Repair of NM-SiLU and BN-scale pruning** (decision 2). `calib` resets every BatchNorm, so it also overwrites the intercept that `nm_silu` moved into BatchNorm running means. Only the shift into head-convolution biases and α remain different from `nm_silu_noshift`. If the team wants the SiLU ablation without data, use `none` for the three NM variants (but M06b found mAP near 0 then).
2. **Time.** About 260 GPU-hours, against 101 in the spec plan. See the cuts above.
3. **The second agreement pass and the recovery time were not measured** on full views.
4. **Shared B and D jobs carry block B's priority (11)** when B is added first. That is fine: they are block B's work too.
5. **Test order.** The fast tests and the steps were written together, so most tests were not seen failing first. Several slow tests failed first for test-code reasons (fixed), and `test_decide_rule` caught a wrong expected value in the test.
6. **Test files on the data disk:** the slow tests make limited views `*-first8` in the real views folder (as the M07 and M08b-1 tests do).

## Acceptance output

Run after the last code commit (`6e0ab8e`), next to the running block A queue. `git status --short` was empty before this report was written.

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
............................s........................................... [ 18%]
........................................................................ [ 36%]
........................................................................ [ 55%]
........................................................................ [ 73%]
........................................................................ [ 91%]
................................                                         [100%]
=============================== warnings summary ===============================
tests/test_compress_baselines.py: 9 warnings
tests/test_fold.py: 12 warnings
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1226138) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
391 passed, 1 skipped, 104 deselected, 21 warnings in 256.18s (0:04:16)
(exit 0)

$ pixi run pytest -q -m slow tests/test_pipeline_bcdl.py tests/test_pipeline_steps.py tests/test_pipeline_blocks.py
........                                                                 [100%]
=============================== warnings summary ===============================
tests/test_pipeline_steps.py: 22 warnings
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1228066) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
8 passed, 86 deselected, 22 warnings in 418.24s (0:06:58)
(exit 0)

$ pixi run python scripts/jobqueue.py status
waiting 288, running 1, done 65, failed 0, remaining 81.64 GPU-hours
(exit 0)

$ pixi run python scripts/jobqueue.py add configs/experiments/A.yaml --dry-run
Block A: 286 jobs, 77.22 GPU-hours (estimated)
  eval-orig       40 jobs      2.80 GPU-hours
  eval-retrain    40 jobs      2.80 GPU-hours
  eval-clean       6 jobs      0.42 GPU-hours
  tune            16 jobs     16.00 GPU-hours
  run            160 jobs     48.00 GPU-hours
  ablation        24 jobs      7.20 GPU-hours
Would add 0 jobs (286 already in the queue). Nothing was added (dry run).
(exit 0)

$ pixi run python scripts/jobqueue.py add configs/experiments/B.yaml --dry-run
Block B: 206 jobs, 57.66 GPU-hours (estimated)
  ratio-rule     2 jobs      2.00 GPU-hours
  sweep         72 jobs     20.17 GPU-hours
  ref           36 jobs      5.19 GPU-hours
  ablation      24 jobs     12.56 GPU-hours
  recovery      72 jobs     17.74 GPU-hours
Would add 206 jobs (0 already in the queue). Nothing was added (dry run).
(exit 0)

$ pixi run python scripts/jobqueue.py add configs/experiments/C.yaml --dry-run
Block C: 500 jobs, 131.30 GPU-hours (estimated)
  RM    50 jobs      8.80 GPU-hours
  OM    50 jobs      9.30 GPU-hours
  UM   200 jobs     37.20 GPU-hours
  MU   200 jobs     76.00 GPU-hours
Would add 500 jobs (0 already in the queue). Nothing was added (dry run).
(exit 0)

$ pixi run python scripts/jobqueue.py add configs/experiments/D.yaml --dry-run
Block D: 502 jobs, 90.78 GPU-hours (estimated)
  sweep        360 jobs     56.80 GPU-hours
  designs       60 jobs     19.03 GPU-hours
  rates         72 jobs     11.95 GPU-hours
  projection    10 jobs      3.00 GPU-hours
Would add 502 jobs (0 already in the queue). Nothing was added (dry run).
(exit 0)

$ pixi run python scripts/jobqueue.py add configs/experiments/L.yaml --dry-run
Block L: 42 jobs, 1.18 GPU-hours (estimated)
  latency       38 jobs      1.14 GPU-hours
  efficiency     4 jobs      0.04 GPU-hours
Would add 42 jobs (0 already in the queue). Nothing was added (dry run).
(exit 0)

$ pixi run python scripts/jobqueue.py status
waiting 288, running 1, done 65, failed 0, remaining 81.64 GPU-hours
(exit 0)

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
(exit 0)

$ git status --short
(exit 0)
```
