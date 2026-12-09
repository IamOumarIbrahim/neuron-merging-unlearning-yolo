# M08b-1 report: block A jobs for the run queue

Block A is ready to add to the queue. It has 286 jobs and about 77 GPU-hours. Every acceptance test passes (output at the end). Nothing was added to the real queue. Nothing was pushed.

## What was built

| File | Content |
|---|---|
| `src/nmu/pipelines/blocks.py` | `block_A(cfg) -> list[Job]` and `group_of(job_id)`. Imports only `nmu.queue.store`. |
| `src/nmu/pipelines/__init__.py` | Package |
| `configs/experiments/A.yaml` | Models, flip sets, methods, ablation, evaluation parts, priorities, estimated hours |
| `src/nmu/queue/blocks.py` | `BLOCKS["A"]` (imports `nmu.pipelines.blocks` only when called, so no circular import). `group_of(block, job_id)` for the dry run. |
| `scripts/jobqueue.py` | `add <block.yaml> --dry-run`: jobs and GPU-hours per group, how many are already in the queue. Adds nothing and does not rewrite `STATE.md`. |
| `scripts/pipeline_eval.py` | Evaluates one finished block T model by run ID. Writes `runs/T/<run id>/eval-<flip id>/` (or `eval-clean/`): `metrics.json`, `test_stats.npz`, `boxes.npz`, then `DONE`. |
| `tests/test_pipeline_blocks.py` | 21 fast tests: counts, IDs, dependencies, pairing, priorities, safe commands, registry, dry run |
| `tests/test_pipeline_eval.py` | 5 fast tests and 3 slow GPU tests (wrapper, killed job, one job of each group through the real runner) |

## Jobs and estimated GPU-hours

| Group | Jobs | Hours per job | GPU-hours | Priority |
|---|---:|---:|---:|---:|
| eval-orig | 40 | 0.07 | 2.80 | 6 |
| eval-retrain | 40 | 0.07 | 2.80 | 6 |
| eval-clean | 6 | 0.07 | 0.42 | 6 |
| tune | 16 | 1.0 | 16.00 | 6 |
| run | 160 | 0.3 | 48.00 | 7 (headline flip set, 8 jobs), 8 |
| ablation | 24 | 0.3 | 7.20 | 9 |
| Total | 286 | | 77.22 | |

The hours live in `A.yaml`. The parent corrects them after the first real jobs.

## How the six review points are handled

1. **No path or new placeholder in a command.** Models are named by run ID. A test checks every command for the data root, the repository path, `/home`, `/run`, `/media`, `/mnt`, `~`, `$`, a leading `/`, and any `{` or `}`. It also checks that the runner's own `expand()` leaves every command unchanged. One exception, on purpose: the ablation's `--hparams` value is the JSON `{"epochs": E}`, as the prompt fixes it. It is one list item. The runner only replaces the text `{views_dir}`, so the JSON passes through unchanged (tested). The end-to-end test ran it through the real runner.
2. **Unlearning before tuning.** Every unlearning run and ablation run depends on the tuning job of the same model, flip type and method, plus both training jobs. A test checks this for all 184 runs. In the end-to-end test the unlearning jobs were added before the tuning job, and they still started only after it finished.
3. **Evaluation killed halfway.** A folder counts as done only with `DONE` and `metrics.json`. Otherwise the wrapper deletes the old files and evaluates again. `DONE` is written last. A folder with `DONE` but other settings (run, flip set, reference, parts, limit) is an error, never reused and never overwritten.
4. **Reference pairing.** Originals use `T-<model>-retain_r<rate>_s<seed>-e100` of the same model, rate and seed. A test checks the pairing of every evaluation, tuning, unlearning and ablation job.
5. **GPU memory.** GPU tests use batch 8 and 8 images per view. They ran next to block T training without trouble.
6. **Tracked config files.** Tests write tuned settings into a temporary folder (`--config-dir`). The end-to-end test checks that `configs/unlearn/` is unchanged afterwards. It also saves and restores `.ultralytics/settings.json`, because the jobs in the temporary data root rewrite it.

## The end-to-end test

`test_job_commands_run` builds a temporary data root. Its `datasets` and `weights` link to the real ones. Its three block T runs (`T-yolov8n-confusion_r10_s0-e100`, `...-retain_r10_s0-e100`, `...-clean_s0-e100`) are the M04 smoke YOLOv8n, marked done in a temporary queue. It then takes six real block A jobs (one per group) and adds small test settings at the end of each command: `--limit 8`, batch 8, the small M07 case views (`--data`), 1 epoch, a temporary `--config-dir`. The real runner (`jobqueue.py run --exit-when-idle`) runs them with `pixi run`. All six end `done` with exit code 0. A second pass over the same six jobs finishes each one at once. Time: about 70 seconds.

## Notes for the parent

- **Tuning jobs write tracked files.** The 16 tuning jobs write `configs/unlearn/yolov8n-*.yaml` and `yolo11n-*.yaml` in the working tree. `git status` will show them during block A. Commit them after tuning (they are results the paper needs).
- **Uniform runs wait for uniform tuning.** Each method is tuned on `<type>_r10_s0`. So all uniform runs wait for `T-<m>-uniform_r10_s0-e100` and `T-<m>-retain_r10_s0-e100`.
- **Evaluation folders sit inside the training run folders.** If a training run is ever deleted and trained again, delete its `eval-*` folders too, or the old results stay.
- **Order of work.** Block T has priorities 1 to 5 and block A 6 to 9, so block T always finishes first. After block T, the 102 priority-6 jobs (evaluations and tuning) run first, then the headline runs, then the other runs, then the ablation.
- **`--dry-run` reads the real queue database but writes nothing.** `status` gave the same line before and after.
- Not done here: adding block A to the real queue (the parent does this).

## Open issues

1. **Estimated hours are guesses.** The M05 check took about 4 minutes per full evaluation next to training. Tuning and unlearning times on full views were never measured (M07 open issue 5).
2. **SSD memory.** SSD needs about 3.7 GB at batch 16. Block A starts only after block T, so the GPU is free then. If block A is ever run next to training, SSD jobs may run out of memory.
3. **Test files on the data disk.** The slow tests use the limited views `*-first8` in the real views folder (most were already made by M07) and the M07 small-case views.
4. **Test order in task 2.** The wrapper script was written right after its tests, so the slow tests were not seen failing first. The fast tests of task 1 were seen failing first (23 failed before the code).

## Acceptance test output

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
........................................................................ [ 32%]
........................................................................ [ 65%]
........................................................................ [ 98%]
...                                                                      [100%]
219 passed, 89 deselected in 50.20s
(exit 0)

$ pixi run pytest -q -m slow tests/test_pipeline_blocks.py tests/test_pipeline_eval.py
...                                                                      [100%]
3 passed, 26 deselected in 83.58s (0:01:23)
(exit 0)

$ pixi run python scripts/jobqueue.py status
waiting 10, running 1, done 57, failed 0, remaining 20.38 GPU-hours
(exit 0)

$ pixi run python scripts/jobqueue.py add configs/experiments/A.yaml --dry-run
Block A: 286 jobs, 77.22 GPU-hours (estimated)
  eval-orig       40 jobs      2.80 GPU-hours
  eval-retrain    40 jobs      2.80 GPU-hours
  eval-clean       6 jobs      0.42 GPU-hours
  tune            16 jobs     16.00 GPU-hours
  run            160 jobs     48.00 GPU-hours
  ablation        24 jobs      7.20 GPU-hours
Would add 286 jobs (0 already in the queue). Nothing was added (dry run).
(exit 0)

$ pixi run python scripts/jobqueue.py status
waiting 10, running 1, done 57, failed 0, remaining 20.38 GPU-hours
(exit 0)

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
(exit 0)

$ git status --short
(empty)
```

`git status --short` was empty after the last code commit (`a0b70e4`) and before this report was written.
