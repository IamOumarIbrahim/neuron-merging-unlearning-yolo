Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort high
```

---

# M08b-2: pipelines for blocks B, C, D and L (compression, order, relapse, efficiency)

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), running the block A queue while you work.
3. Three questions: how close cheap unlearning gets to retraining (blocks A, B); whether to unlearn or merge first (block C); whether merging brings the wrong labels back (block D).
4. Design: `docs/STUDY_SPEC.md` (read Sections 9.4, 9.5, 9.7, 9.8, 10, 11, 13 and 14 carefully). Plan: `docs/PLAN.md` (Sections 3.1, 5 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

Read the reports in `docs/modules/` first: M05, M06a, M06b, M06b_fix1, M07, M08, M08b-1. In short:

- **Block T** trained models: `runs_dir()/T/T-<m>-<view>-e100/weights/last.pt` with `DONE`. Views: `<type>_r<rate>_s<seed>` (original models, bad labels included), `retain_r<rate>_s<seed>` (retraining models), `clean_s<seed>`.
- **Block A** (queued now, about 3 days): unlearned models `ckpt_dir()/A/A-<m>-<flip>-<method>-sel/` with `DONE` written last (M07 save format). Methods `ft`, `neggrad_plus`, `scrub`, `ssd`. Tuned settings in `configs/unlearn/<m>-<type>.yaml`. Block A's generator is `nmu.pipelines.blocks.block_A`, registered in `nmu.queue.blocks.BLOCKS`. Its evaluation wrapper is `scripts/pipeline_eval.py`.
- **M07:** `nmu.unlearn.jobs.unlearn_job(model=..., flip_id=..., method=..., seed=..., run_id=..., selected=True, ref=..., out_root=...)`. It accepts a `.pt` path or a training run ID, and exits at once when its output is complete.
- **M06a, M06b:**
  - `nmu.compress.compress(model, method, p, repair, calib_ids=..., region=..., group_design=..., seed=..., t=...) -> (model, report)`.
  - Methods: `fold` (repairs `ar`, `calib`, `none`), `nm_silu` (with the intercept from M06b fix 1), `nm_silu_noshift`, `nm_vanilla`, `bn_prune`, `int8`, `int4`.
  - Group-size designs `G1`, `G2`. `recover.recover(model, view, run_id, seed, epochs=5)`. `save_model`, `load_model`.
  - `nmu.compress.analysis.projection_report(model_ref, model_new, p, seed, repair)`.
- **M05:** `nmu.eval.evaluate(model, flip_id, ref_model, parts, *, out_dir, batch, limit)`. Parts: `test`, `val`, `forget`, `control`, `agreement`, `efficiency`, `latency`. `lat_gpu_busy` is True when another process used the GPU during the latency test.
- **M08:** the run queue (`nmu.queue.store.QueueStore`, `Job`). `add` skips job IDs that already exist. The runner runs **one job at a time**, by priority (lower first), then by order added.

## Hard constraints from the live queue

1. **The queue runner is running now, from the code it loaded at start.** It fills in only the placeholder `{views_dir}` in job commands. So every command you generate must hold no data-root path, no `/home`, no `/run` and no `{` other than `{views_dir}`. Name every model by an ID (`T-...`, `A-...`, or the compressed-model IDs below), and resolve IDs to paths inside the scripts with `nmu.paths`.
2. **Queue jobs import the code in this working tree.** Never edit what block A jobs use: `src/nmu/eval/`, `src/nmu/unlearn/`, `src/nmu/train.py`, `src/nmu/runlog.py`, `src/nmu/paths.py`, `src/nmu/flips.py`, `src/nmu/views.py`, `src/nmu/data/`, `src/nmu/queue/runner.py`, `src/nmu/queue/store.py`, `src/nmu/queue/lock.py`, `src/nmu/queue/proc.py`, and the scripts `train.py`, `evaluate.py`, `unlearn.py`, `unlearn_tune.py`, `pipeline_eval.py`. Do not edit `src/nmu/compress/` either (M06b is finished there). You may change `src/nmu/pipelines/` (add new files, and add to `blocks.py` without changing `block_A`'s output), the registry in `src/nmu/queue/blocks.py`, `scripts/jobqueue.py` (only if needed), and add new scripts, configs and tests. If you need a change elsewhere, ask the parent session first. Never change `pixi.toml` or `pixi.lock`.
3. **Block A uses priorities 6 to 9.** Blocks B, C, D and L use 10 and higher, so block A finishes first.

## Your task

Write the job generators, the block files `configs/experiments/B.yaml`, `C.yaml`, `D.yaml`, `L.yaml`, and the pipeline scripts that turn spec Sections 9.7, 9.8, 10.2 and 13 into queue jobs. Every job is idempotent: when its output exists with a `DONE` marker, it exits at once with code 0.

**Out of scope:** adding to the real queue (the parent does that), statistics and tables (M09), figures, changes to compression or unlearning maths.

## Fixed decisions (do not change)

### Shared pieces

| Item | Rule |
|---|---|
| Compressed-model ID | One canonical ID per (source model, compression setting): `K-<source id>-<method>-<repair>-p<P as 2 digits>`, plus `-<G1g5>` style for designs, `-<region>` when not `all`, `-rec-<view>` with a recovery fine-tune. Example: `K-T-yolov8n-confusion_r10_s0-e100-fold-ar-p30-rec-confusion_r10_s0`. INT8 and INT4 use `-int8`, `-int4` and no `p`. Output folder `ckpt_dir()/K/<id>/`. Every block reuses the same ID for the same thing, so nothing is computed twice. |
| Saving | Write to a temporary file, then rename. `DONE` is written last. Save the model file only for points that another step reads (mild and strong, every model of block C, every recovery result). Sweep points scored on the forget set only keep `metrics.json` and `report.json`, not the model. |
| Evaluation output | `metrics.json`, the compression report, and the M05 `test_stats.npz` and `boxes.npz` where M05 writes them, in `<folder>/eval-<flip id>/`, `DONE` last. |
| Recovery fine-tune | 5 epochs, learning rate 1e-3, `nbs` equal to the batch (spec 9.7, `recover` already does this). **Block B: the model's own training view** (`<flip id>`, bad labels included). **Blocks C and D: the retain view** `retain_r<rate>_s<seed>`. |
| Seed | Every compression and recovery uses the flip set's seed. |
| `nm_silu` threshold | `t = 0.1` (the default). `t = 0.3` is not swept in the core study. |
| Calibration images | `fold` repair `calib`: 512 images of the retain view `retain_r<rate>_s<seed>` (`nmu.compress.repair.calib_ids`). |

### Block B (RQ1 compression, spec 10.2)

| Group | Jobs |
|---|---|
| Ratio rule | Per model, on `R→M` with recovery, seed 0, class-confusion 10% (retraining model, `fold` repair `ar`, recovery on its retain view): for p in {0.1, 0.2, 0.3, 0.5, 0.7}, the validation mAP50-95 (part `val`). **Mild** = the largest p whose drop from the retraining model's validation mAP50-95 is at most 1.0 point. **Strong** = the largest p with a drop of at most 5.0 points. If no p qualifies, use 0.1 (and strong ≥ mild). Writes `configs/experiments/ratios.yaml` (tracked, one entry per model, with the measured values). The `R→M` models it makes are the block C `R→M` models of seed 0 (same IDs). Priority 10, so it runs first. |
| Sweeps | The 12 original models at 10% (both types, seeds 0–2, both models): `fold` (`ar`, `calib`), `nm_silu`, `bn_prune` at the 5 ratios, plus `int8` and `int4`. No fine-tune. Parts `test, forget, control, agreement` (reference: the retraining model of the same rate and seed). |
| Ablations | Class-confusion 10%, seeds 0–2, both models: `fold` repair `none`, `nm_vanilla` and `nm_silu_noshift` over the 5 ratios. `fold` (`ar`) with G1 g = 2, 5, 10, 20, 50 and G2 g = 2, 5, 10, 20, 50 at the strong ratio (G2 skips infeasible groups, as M06b does). `fold` (`ar`) with regions `backbone`, `neck`, `head` at the strong ratio. Parts `test, forget, control, agreement`. |
| Recovery | At mild and strong: `fold` (`ar`), `nm_silu`, `bn_prune` on the 12 original models, each followed by recovery on **the model's own training view**. 72 recovery runs. Parts `test, forget, control, agreement`. |

### Block C (RQ2 order, spec 9.7)

Units: class-confusion 10%, seeds 0–4, both models (10 units). Compression `fold` repair `ar` at mild and strong, each pipeline with and without recovery (retain view). Plus `nm_silu` at the strong ratio, **with recovery only** (without recovery, Neuron Merging drops the models to near zero mAP, M06b report).

| Pipeline | Steps | Reuses |
|---|---|---|
| `R→M` | retraining model → compress → (recovery) → evaluate | |
| `U→M` | block A unlearned model → compress → (recovery) → evaluate | block A's `A-<m>-<flip>-<method>-sel` |
| `M→U` | original → compress → (recovery) → unlearn with the same tuned setting (`selected=True`, same seed) → evaluate | the compressed original of `O→M` |
| `O→M` | original → compress → (recovery) → evaluate | |

Per unit and ratio and recovery choice: 1 + 4 + 4 + 1 = 10 pipelines. Evaluation parts `test, forget, control, agreement`, with two references: the compressed retraining model at the same setting (`agree_f1`) and the plain retraining model (`agree_f1_raw`, and the other agreement keys with the suffix `_raw`).

### Block D (RQ3 relapse, spec 9.8)

| Group | Jobs |
|---|---|
| Sweeps | For each of the 10 units and each of its 6 models (4 unlearned, retraining, original): `fold` (`ar`, `calib`), `nm_silu`, `bn_prune` at the 5 ratios, plus `int8`, `int4`, no recovery. Points at mild and strong: parts `test, forget, control, agreement` (two references as in block C). Other points: part `forget` only. |
| Designs and regions | Same 60 models: `fold` (`ar`) with G1 and G2 (g = 2, 5, 10, 20, 50) and regions `backbone`, `neck`, `head`, at the strong ratio. Part `forget` only, except that the compressed retraining model of each setting also gets `test`. |
| Rates | Rates 5% and 20%, class-confusion, seeds 0–2, both models, the same 6 models: `fold` (`ar`) at mild and strong, no recovery. Parts `test, forget, control, agreement`. |
| Projection | One CPU job per unit: `projection_report(original, unlearned, p, seed, repair="ar")` for the 4 unlearned models and the 5 ratios, written to `ckpt_dir()/D/projection/<unit>.csv`. |

Block D shares points with blocks B and C (the original models of seeds 0–2, the `O→M` and `U→M` models). Same ID, same command: `add` skips it. Test that every shared ID has the same command in both blocks.

### Block L (efficiency)

Each distinct architecture: each model × each width setting (the 5 ratios, the G1 and G2 settings, the 3 regions at strong) plus the unmerged models. All methods give the same widths at the same p, so use `fold` (`ar`) on the seed 0 class-confusion 10% original. INT8 and INT4 are simulated, so they get the `efficiency` part (parameters, FLOPs, size) but no latency. Parts `efficiency, latency` on GPU and CPU. If `lat_gpu_busy` is True, wait 60 seconds and retry, at most 10 times, then fail with a clear message. Priority 14 (last).

### Job granularity and priorities

- Sweep and design jobs: one job per (source model, method and repair), covering its ratios or settings. Each point has its own folder and `DONE`. A rerun skips finished points.
- Pipeline and recovery jobs: one job per pipeline, so dependencies stay simple.
- Priorities: ratio rule 10, block B 11, block C 12, block D 13, block L 14.
- Dependencies: every job depends on the block T and block A jobs whose models it reads, and on the ratio-rule job whenever it reads a ratio. Jobs read `configs/experiments/ratios.yaml` at run time, never at generation time.
- Estimated hours go in the block YAML files, not in code. Start from spec Section 14 and these measurements: one full evaluation (test with two passes, forget, control, agreement) takes about 4 minutes next to training, a forget-only evaluation is much shorter (measure it), a recovery fine-tune about 0.17 hours, an unlearning run about 0.3 hours.

## Interfaces

- `nmu.pipelines.blocks` (or new modules it imports): `block_B(cfg)`, `block_C(cfg)`, `block_D(cfg)`, `block_L(cfg) -> list[Job]`, registered as `"B"`, `"C"`, `"D"`, `"L"` in `nmu.queue.blocks.BLOCKS` without a circular import. `block_A` must give exactly the same jobs as before (test it).
- `nmu.pipelines.steps`: `compress_point(source_id, method, repair, p, *, design, region, recover_view, parts, refs)`, `order_pipeline(unit, pipeline, method, ratio, recover)`, `ratio_rule(model)`, `projection(unit)`, `latency(arch)`. Each resolves IDs with `nmu.paths`, is idempotent and saves atomically.
- Scripts, each a thin wrapper around one step: `scripts/pipeline_compress.py`, `scripts/pipeline_order.py`, `scripts/pipeline_ratio_rule.py`, `scripts/pipeline_projection.py`, `scripts/pipeline_latency.py`. Arguments are IDs and numbers, never paths.
- `scripts/jobqueue.py add configs/experiments/<B|C|D|L>.yaml --dry-run` prints the job count per group and the estimated GPU-hours, and adds nothing.

## Review focus (failure modes no one asked about, but a user will hit)

1. A block C or D job starts before the ratio rule is decided, or before its unlearned model exists. Dependencies must prevent it.
2. The same compressed model is computed by several jobs, or by two blocks with different commands. Canonical IDs and a test of shared IDs prevent it.
3. A job killed halfway leaves a half-written checkpoint or a `metrics.json` without `DONE`. Only a renamed file plus `DONE` counts as finished.
4. Recovery data mixed up: block B uses the model's own training view, blocks C and D the retain view. A silent mix-up changes the meaning of RQ1 and RQ2. Test both.
5. `M→U` unlearns a compressed model. Check that `unlearn_job` handles the narrower widths (SSD Fisher, SCRUB teacher copy, FT) and saves a model that `YOLO()` loads.
6. The relapse formula needs the compressed retraining model at every setting where an unlearned model is compressed. Test that every block D point on an unlearned model has its matching retraining point.
7. Disk: report the size of one saved point and the total for all blocks. The data disk has about 330 GB free.

## Tasks

### Task 1: generators, counts, block files

**Files:** new modules in `src/nmu/pipelines/`, `configs/experiments/B.yaml`, `C.yaml`, `D.yaml`, `L.yaml`, `tests/test_pipeline_bcdl.py`. Registry entries in `src/nmu/queue/blocks.py`.

- [ ] Step 1: tests: exact job and point counts per group, unique IDs, every dependency exists (in the same block, or as a block T, block A or ratio-rule job ID), shared IDs have identical commands across blocks, no forbidden text in any command, priorities, `block_A` unchanged, `--dry-run` adds nothing to a temporary queue database.
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

### Task 2: pipeline steps and scripts

**Files:** `src/nmu/pipelines/steps.py`, the five scripts, `tests/test_pipeline_steps.py`.

- [ ] Step 1: tests (marked `slow` and `gpu`, on the M04 smoke models and small views, `limit` small, batch 8 or less, in temporary output folders):
  - `test_order_pipelines_run`: `RM`, `UM` (with `ssd`), `MU` (with `ssd` and with `ft`) and `OM` each run end to end and write the model, `metrics.json` and `DONE`, with both agreement references.
  - `test_reuse`: a second `UM` call does not recompute the compressed model or the unlearned model (count calls).
  - `test_atomic_save`: a step killed during save leaves nothing that counts as finished.
  - `test_recovery_data`: block B recovery uses view `<flip_id>`, block C recovery uses `retain_r<rate>_s<seed>` (check the view passed to `recover`).
  - `test_ratio_rule`: hand-made validation numbers give the right mild and strong values, including the "none qualifies" case.
  - `test_sweep_skips_done`: a sweep job with two finished points runs only the others.
  - `test_projection_job`: writes the CSV with the M06b columns.
  - `test_job_commands_run`: one job of each kind, run through a temporary queue with the real runner, finishes with exit code 0 on smoke models.
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q -m slow tests/test_pipeline_bcdl.py tests/test_pipeline_steps.py tests/test_pipeline_blocks.py
for b in A B C D L; do pixi run python scripts/jobqueue.py add configs/experiments/$b.yaml --dry-run; done
pixi run python scripts/jobqueue.py status    # unchanged by the dry runs
pixi run lint
git status --short          # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Outputs go under the data root. Never write the data-root path into a tracked file.
- The GPU runs the block A queue. Keep GPU tests small. Never stop, pause or add jobs to the real queue. Use a temporary queue database in tests.
- Tests that write `configs/experiments/ratios.yaml` or `configs/unlearn/*.yaml` must write into a temporary folder, never into the repository.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.
- The parent session is "NeuronMerging parent session". You may message it with a design question if you are blocked.

## Closing step

1. Write `docs/modules/M08b-2_report.md`: what you built, the job counts, points and estimated GPU-hours per block and group, disk use, the full output of every acceptance test, and open issues.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed. Do not end a turn while background tests still run.
